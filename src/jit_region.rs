//! Shared hot-region discovery, boundary checking, and code-version validation.
//!
//! Used by both the native Cranelift JIT (`feature = "jit"`) and the
//! WebAssembly region JIT (`feature = "jit-wasm"`).

use crate::PpcMemory;

/// Maximum number of basic blocks included in one hot region.
pub(crate) const REGION_MAX_BLOCKS: usize = 32;
/// Maximum number of guest PowerPC instructions included in one hot region.
pub(crate) const REGION_MAX_INSTRUCTIONS: usize = 512;

/// A region to compile: `(start_pc, instruction_words, in_region_successor_indices)`
/// for each block, with block `0` as the region entry.
pub(crate) type RegionSpec = Vec<(u32, Vec<u32>, Vec<usize>)>;

/// Assembled metadata and compiler input for a hot region.
#[derive(Debug, Clone)]
pub(crate) struct BuiltRegion<K> {
    pub(crate) keys: Vec<K>,
    pub(crate) spec: RegionSpec,
    pub(crate) lo: u32,
    pub(crate) hi: u32,
    pub(crate) spans: Vec<(u32, u32)>,
    pub(crate) blocks: Vec<(u32, u64, Vec<u32>)>,
}

/// Return the current cache token for `pc` if either the token or every
/// instruction word in `words` still matches `mem`.
pub(crate) fn words_current<M: PpcMemory + ?Sized>(
    mem: &mut M,
    pc: u32,
    token: u64,
    words: &[u32],
) -> Option<u64> {
    let global = mem.global_instruction_cache_token();
    if global == Some(token) {
        return Some(token);
    }
    let page = mem.instruction_cache_token(pc);
    if page == Some(token) {
        return Some(token);
    }
    let now = page.or(global)?;
    words
        .iter()
        .enumerate()
        .all(|(index, &word)| {
            mem.read_instruction_u32_be(pc.wrapping_add(index as u32 * 4)) == Some(word)
        })
        .then_some(now)
}

/// Revalidate every block in `blocks` under `epoch`, refreshing each block's
/// token when its words are unchanged. Returns `false` if `epoch == 0` or any
/// block's instruction words changed or became uncacheable.
pub(crate) fn region_blocks_current<M: PpcMemory + ?Sized>(
    mem: &mut M,
    blocks: &mut [(u32, u64, Vec<u32>)],
    epoch: u64,
) -> bool {
    if epoch == 0 {
        return false;
    }
    for (pc, token, words) in blocks.iter_mut() {
        match words_current(mem, *pc, *token, words) {
            Some(now) => *token = now,
            None => return false,
        }
    }
    true
}

/// Whether compiled code covering guest code `[lo, hi)` may run without the
/// outer run loop seeing `halt_pc`, an import trap, or a native-return PC.
#[inline]
pub(crate) fn span_clear(
    lo: u32,
    hi: u32,
    halt_pc: u32,
    trap_base: u32,
    import_count: u32,
    return_pc: Option<u32>,
) -> bool {
    let inside = |target: u32| (target & 3) == 0 && target.wrapping_sub(lo) < hi.wrapping_sub(lo);
    let trap_end = trap_base.wrapping_add(import_count.wrapping_mul(4));
    let traps = import_count > 0 && trap_base < hi && trap_end > lo;
    !(inside(halt_pc) || traps || return_pc.is_some_and(inside))
}

/// Whether a region with bounding box `[lo, hi)` and per-block `spans` is
/// clear of `halt_pc`, import traps, and `return_pc`.
pub(crate) fn region_clear(
    lo: u32,
    hi: u32,
    spans: &[(u32, u32)],
    halt_pc: u32,
    trap_base: u32,
    import_count: u32,
    return_pc: Option<u32>,
) -> bool {
    span_clear(lo, hi, halt_pc, trap_base, import_count, return_pc)
        || spans.iter().all(|&(span_lo, span_hi)| {
            span_clear(
                span_lo,
                span_hi,
                halt_pc,
                trap_base,
                import_count,
                return_pc,
            )
        })
}

/// Discover a hot region starting at `root_key` by BFS over `expand_successors`,
/// validating every included block against `mem`.
///
/// Returns `None` if no in-region edges exist (for example, a single straight
/// block with no loop or in-region successor).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_region<K, M, Expand, Links, Cur>(
    root_key: K,
    root_pc: u32,
    root_token: u64,
    root_words: Vec<u32>,
    mut expand_successors: Expand,
    mut known_links: Links,
    mut current_block: Cur,
    mem: &mut M,
) -> Option<BuiltRegion<K>>
where
    K: Copy + Eq,
    M: PpcMemory + ?Sized,
    Expand: FnMut(K, &mut dyn FnMut(K, u32, u32)),
    Links: FnMut(K, &mut dyn FnMut(u32, u32)),
    Cur: FnMut(K, &mut M) -> Option<(u64, Vec<u32>)>,
{
    let mut blocks: Vec<(K, u32, u64, Vec<u32>)> =
        vec![(root_key, root_pc, root_token, root_words)];
    let mut instructions = blocks[0].3.len();
    let mut next = 0;
    let mut candidates: Vec<(K, u32, u32)> = Vec::new();
    while next < blocks.len() {
        let key = blocks[next].0;
        candidates.clear();
        expand_successors(key, &mut |target_key, target_pc, target_len| {
            candidates.push((target_key, target_pc, target_len));
        });
        for &(target_key, target_pc, target_len) in &candidates {
            if target_len > 0
                && !blocks.iter().any(|block| block.0 == target_key)
                && blocks.len() < REGION_MAX_BLOCKS
                && instructions + target_len as usize <= REGION_MAX_INSTRUCTIONS
                && let Some((token, words)) = current_block(target_key, mem)
                && words.len() == target_len as usize
            {
                blocks.push((target_key, target_pc, token, words));
                instructions += target_len as usize;
            }
        }
        next += 1;
    }

    let mut spec: RegionSpec = Vec::with_capacity(blocks.len());
    let mut keys: Vec<K> = Vec::with_capacity(blocks.len());
    let (mut lo, mut hi) = (u32::MAX, 0u32);
    let mut spans = Vec::with_capacity(blocks.len());
    let mut region_blocks = Vec::with_capacity(blocks.len());
    let mut edge_count = 0usize;

    for (key, pc, token, words) in &blocks {
        let mut successors: Vec<usize> = Vec::new();
        known_links(*key, &mut |link_pc, link_len| {
            if link_len == 0 {
                return;
            }
            let position = blocks
                .iter()
                .position(|block| block.1 == link_pc && block.3.len() == link_len as usize);
            if let Some(position) = position
                && !successors.contains(&position)
            {
                successors.push(position);
            }
        });
        edge_count += successors.len();
        let end = pc.saturating_add(words.len() as u32 * 4);
        lo = lo.min(*pc);
        hi = hi.max(end);
        keys.push(*key);
        spans.push((*pc, end));
        region_blocks.push((*pc, *token, words.clone()));
        spec.push((*pc, words.clone(), successors));
    }

    if edge_count == 0 {
        return None;
    }

    Some(BuiltRegion {
        keys,
        spec,
        lo,
        hi,
        spans,
        blocks: region_blocks,
    })
}
