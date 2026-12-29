const kernel = @import("kernel.zig");
const Away = @import("Away.zig");
const Chain = @import("Chain.zig");
const Layer = @import("Layer.zig");
const Memory = @import("Memory.zig");
const Region = @import("Region.zig");

const E = kernel.E;

/// Once writes reach neighbouring pages, the pages of their small aligned run
/// that this region may still map from below can be unmapped with the same
/// range flush. They are not copied up with the faulting page: a page never
/// written again keeps sharing the layer below, a read fault may map it there
/// again, and a write fault of a page already unmapped copies up without
/// another flush. Batching begins only once a write of the run, or of a page
/// next to it, says that the writes are dense; one sparse write unmaps no
/// neighbour. A run never crosses a word of 64 pages, so all its faults hold
/// the same bucket: none can map a neighbour below again between the zap and
/// the bit clear that follows it.
const zap_run_pages = 8;

fn writable(region: *Region, index: u64) bool {
    if (index >= region.pages) return false;
    const bit = @as(u64, 1) << @intCast(index % 64);
    return @atomicLoad(u64, &region.writable[index / 64], .monotonic) & bit != 0;
}

/// A page copied up is unmapped everywhere before it is copied, not after:
/// every write to it from then on faults, waits for the bucket, and goes to
/// the own layer's copy.
const Copying = struct {
    region: *Region,
    index: u64,
    current: ?*kernel.Page,
    zapped: bool = false,
    zap_first: u64 = 0,
    zap_count: u64 = 0,

    /// The page below needs unmapping only where this region may map it:
    /// the fault's own mapping has it, or a read fault of the region mapped
    /// it, or a freeze left it there. Other regions that map it (machines
    /// started from the same point) have it in mappings of their own.
    pub fn before(copying: *Copying) void {
        copying.plan();
        if (copying.zap_count == 0) return;
        copying.region.zap(copying.zap_first, copying.zap_count);
        copying.zapped = true;
        copying.clearNeighbours();
    }

    fn plan(copying: *Copying) void {
        const needs_zap = copying.current != null or copying.region.mayMapBelow(copying.index);
        const run_first = copying.index & ~@as(u64, zap_run_pages - 1);
        const end = @min(copying.region.pages, run_first + zap_run_pages);

        if (!copying.dense(run_first, end)) {
            if (!needs_zap) return;
            copying.zap_first = copying.index;
            copying.zap_count = 1;
            return;
        }

        // Take only the contiguous span around the faulting page. A page
        // outside it may already have been copied up by a writer of another
        // processor; a range reaching over that page would unmap its own
        // copy and make the next write fault again.
        var first = copying.index;
        var last = copying.index;
        while (first > run_first and copying.region.mayMapBelow(first - 1)) first -= 1;
        while (last + 1 < end and copying.region.mayMapBelow(last + 1)) last += 1;
        if (!needs_zap and first == copying.index and last == copying.index) return;
        copying.zap_first = first;
        copying.zap_count = last - first + 1;
    }

    fn dense(copying: *Copying, run_first: u64, end: u64) bool {
        if (writable(copying.region, copying.index -| 1) or writable(copying.region, copying.index +| 1)) return true;
        var at = run_first;

        while (at < end) : (at += 1) {
            if (at != copying.index and writable(copying.region, at)) return true;
        }
        return false;
    }

    /// The neighbours are known not to map their pages below once the zap
    /// has returned. Clearing their bits keeps a later write from unmapping
    /// them again; a read before it maps the page below again and sets the
    /// bit again. The faulting page's own bit is cleared only once its copy
    /// is in place, as before.
    fn clearNeighbours(copying: *Copying) void {
        var at = copying.zap_first;
        const end = copying.zap_first + copying.zap_count;

        while (at < end) : (at += 1) {
            if (at != copying.index) copying.region.clearMappedBelow(at);
        }
    }
};

fn served(region: *Region, index: u64, fault: *kernel.VmFault, write: bool, current: ?*kernel.Page) Layer.Error!u32 {
    const chain = @atomicLoad(*Chain, &region.chain, .acquire);
    if (!write) {
        if (try chain.top().lookup(index)) |page| return kernel.page.insert(fault, page, false);
        const page = (try chain.below(index, chain.depth - 1)) orelse kernel.page.zero();
        region.markMappedBelow(index);
        return kernel.page.insert(fault, page, false);
    }
    var copying = Copying{ .region = region, .index = index, .current = current };
    const own = try chain.owned(index, &copying);
    if (own.displaced != null) kernel.hooks.holdCopied();
    region.markWritten(index);
    // The page displaced is mapped in this region only where the region may
    // map it from below, or, for the zero page its own layer held, wherever
    // the zero page is: a page below that only other regions map is mapped
    // in none of this region's mappings.
    const stale = !copying.zapped and if (current) |mapped|
        mapped != own.page
    else if (own.displaced) |displaced|
        region.mayMapBelow(index) or (displaced == kernel.page.zero() and kernel.page.isMapped(displaced))
    else
        false;
    if (own.displaced != null) region.clearMappedBelow(index);
    if (stale) region.zap(index, 1);
    return kernel.page.insert(fault, own.page, true);
}

/// How many pages of memory serving the fault takes, as `served` takes them:
/// one brought back from where it is put away, one read from a layer's
/// file, and for a write the one made in the own layer, unless the own layer
/// has the page already. A page held as zeros is made anew for a write; a
/// read of a page no layer has maps the zero page, which takes none.
fn needed(region: *Region, index: u64, write: bool) u64 {
    const chain = @atomicLoad(*Chain, &region.chain, .acquire);
    var level = chain.depth;
    var first = true;
    while (level > 0) {
        level -= 1;
        const layer = chain.layers[level];
        var entry: u64 = 0;
        if (kernel.store.look(layer.store, index, &entry)) |page| {
            if (!write) return 0;
            if (first) return if (page == kernel.page.zero()) 1 else 0;
            return 1;
        }
        if (Away.slotOf(entry) != 0) return if (write and !first) 2 else 1;
        if (layer.origin == .file and index < layer.pages and !kernel.store.isAbsent(layer.store, index)) return if (write) 2 else 1;
        first = false;
    }
    return if (write) 1 else 0;
}

fn resident(chain: *const Chain, index: u64) ?*kernel.Page {
    var level = chain.depth;
    while (level > 0) {
        level -= 1;
        const layer = chain.layers[level];
        var entry: u64 = 0;
        if (kernel.store.look(layer.store, index, &entry)) |page| return page;
        if (Away.slotOf(entry) != 0) return null;
        if (layer.origin == .file and !kernel.store.isAbsent(layer.store, index)) return null;
    }
    return null;
}

fn bringing(region: *Region, index: u64) bool {
    const chain = @atomicLoad(*Chain, &region.chain, .acquire);
    var level = chain.depth;
    while (level > 0) {
        level -= 1;
        const layer = chain.layers[level];
        var entry: u64 = 0;
        if (kernel.store.look(layer.store, index, &entry) != null) return false;
        if (Away.slotOf(entry) != 0) return true;
    }
    return false;
}

fn around(memory: *Memory, region: *Region, offset: u64, index: u64, fault: *kernel.VmFault) void {
    const chain = @atomicLoad(*Chain, &region.chain, .acquire);
    const first = index & ~@as(u64, Away.run_pages - 1);
    var at = first;
    while (at < first + Away.run_pages and at < region.pages) : (at += 1) {
        if (at == index) continue;
        const near = offset - index + at;
        var located: u64 = 0;
        if (memory.locate(near, &located) != region or located != at) continue;
        const page = resident(chain, at) orelse continue;
        if (kernel.store.get(chain.top().store, at) != page) region.markMappedBelow(at);
        _ = kernel.page.insertNear(fault, @as(i64, @intCast(at)) - @as(i64, @intCast(index)), page);
    }
}

export fn virtax_fault(memory: *Memory, offset: u64, fault: *kernel.VmFault, write: bool, current: ?*kernel.Page) callconv(.c) c_int {
    var index: u64 = 0;
    const region = memory.locate(offset, &index) orelse return -E.FAULT;
    const bucket = Region.bucketOf(index);
    kernel.lock.holdBucket(region.table, bucket);
    if (Away.limited()) {
        const need = needed(region, index, write);
        if (need != 0) {
            kernel.lock.releaseBucket(region.table, bucket);
            if (!Away.roomNow(need)) {
                // page_mkwrite can neither drop its lock nor be retried: the
                // page is unmapped, so that the access faults again as not
                // present, through ->fault, which can.
                if (current != null) {
                    kernel.lock.holdBucket(region.table, bucket);
                    region.zap(index, 1);
                    kernel.lock.releaseBucket(region.table, bucket);
                    return @intCast(kernel.fault.nopage());
                }
                switch (kernel.fault.waiting(fault)) {
                    .not_at_all => return @intCast(kernel.fault.retry()),
                    // Nothing of the VMA, the memory or the region is touched
                    // once the lock is dropped: they may be gone.
                    .after_release => {
                        kernel.fault.release(fault);
                        _ = Away.room(need);
                        return @intCast(kernel.fault.retry());
                    },
                    .in_place => if (Away.room(need) != 0) return @intCast(kernel.fault.nopage()),
                }
            }
            kernel.lock.holdBucket(region.table, bucket);
        }
    }
    defer kernel.lock.releaseBucket(region.table, bucket);
    const brought = bringing(region, index);
    const answer = served(region, index, fault, write, current) catch |failure| return switch (failure) {
        error.OutOfMemory => -E.NOMEM,
        error.Unreadable => -E.IO,
    };
    if (brought) around(memory, region, offset, index, fault);
    return @intCast(answer);
}
