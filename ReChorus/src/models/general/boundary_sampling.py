"""Mine training-only disagreements across the teacher's sampled top-10 cutoff."""
import torch

N_CANDIDATES = 100
N_PROPOSALS = 160
MAX_PER_USER = 8


def _sample_candidates(uid, clicked, generator):
    """Draw a uniform subset without replacement, dropping incomplete rows."""
    device = uid.device
    n_items = clicked.shape[1] - 1
    if n_items <= N_PROPOSALS:
        # For tiny catalogs random keys over the available IDs suffice.
        draws = torch.arange(1, n_items + 1, device=device).expand(uid.numel(), -1)
        valid = ~clicked[uid, 1:]
    else:
        # Bound memory by 160 proposals per user even for a large catalog.
        # Sorting places identical draws together, so each distinct ID gets one key.
        draws = torch.randint(1, n_items + 1, (uid.numel(), N_PROPOSALS),
                              generator=generator, device=device).sort(dim=1).values
        valid = ~clicked[uid[:, None], draws]
        valid[:, 1:] &= draws[:, 1:] != draws[:, :-1]
    keys = torch.rand(draws.shape, generator=generator, device=device)
    values, indices = keys.masked_fill_(~valid, -1).topk(N_CANDIDATES, dim=1, sorted=False)
    return draws.gather(1, indices), (values >= 0).all(dim=1)


@torch.no_grad()
def mine_pairs(users, items, teacher_users, teacher_items, mf_users, mf_items,
               clicked, budget, generator):
    """Return long vectors (uid, a, b) of equal length <= budget on the input device.

    Sample one panel per selected user. a is teacher rank 6–10 and b is rank
    11–15. Require strict student reversal and, if supplied, strict MF agreement.
    The caller fills any shortfall with ordinary random distillation triplets.
    """
    if (mf_users is None) != (mf_items is None):
        raise ValueError('Provide both MF tables or neither')
    device = users.device
    n_users = clicked.shape[0] - 1
    if budget <= 0 or n_users == 0 or clicked.shape[1] <= N_CANDIDATES:
        empty = torch.empty(0, device=device, dtype=torch.long)
        return empty, empty, empty
    if budget < n_users:
        uid = torch.randperm(n_users, device=device, generator=generator)[:budget] + 1
    else:
        uid = torch.arange(1, n_users + 1, device=device)
    candidates, complete = _sample_candidates(uid, clicked, generator)

    def scores(u, i, ids):
        return torch.bmm(i[ids], u[uid, :, None]).squeeze(-1)

    # Only the teacher needs to score all 100. The other models score 10 each.
    top, rank = scores(teacher_users, teacher_items, candidates).topk(15, dim=1)
    window = candidates.gather(1, rank[:, 5:])

    def margin(s):
        return s[:, :5, None] - s[:, None, 5:]

    eligible = complete[:, None, None] & (margin(top[:, 5:]) > 0)
    eligible &= margin(scores(users, items, window)) < 0
    if mf_users is not None:
        eligible &= margin(scores(mf_users, mf_items, window)) > 0

    # Draw up to eight eligible pairs uniformly per user, then shuffle across
    # users before truncation. Compact just once to avoid repeated CUDA syncs.
    keys = torch.rand((uid.numel(), 25), device=device, generator=generator)
    values, pairs = keys.masked_fill_(~eligible.flatten(1), -1).topk(
        MAX_PER_USER, dim=1, sorted=False)
    order = torch.randperm(values.numel(), device=device, generator=generator)
    keep = order[values.flatten()[order] >= 0][:budget]
    row = keep // MAX_PER_USER
    pair = pairs.flatten()[keep]
    return uid[row], window[row, pair // 5], window[row, 5 + pair % 5]
