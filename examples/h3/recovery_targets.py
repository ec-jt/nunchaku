"""Align native Euler trajectories to the released SMD8 video/audio grids."""

import torch


def unpack_native(video, audio, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    video = video.detach().cpu().reshape(1, 37 // pt, 48 // ph, 84 // pw, 24, pt, ph, pw)
    video = video.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, 37, 48, 84).contiguous()
    audio = audio.detach().cpu().reshape(2, 207, 32).permute(2, 0, 1)[None].contiguous()
    return video, audio


def interpolate_states(states, source_grid, target_grid):
    """Piecewise linear interpolation along the actual native Euler solution.

    Video and audio have independent shifted grids; interpolate each separately.
    This is offline trajectory supervision, not a new teacher continuation from
    each student's drifting state and not an end-to-end rollout loss.
    """
    source = torch.as_tensor(source_grid, dtype=torch.float32).cpu()
    target = torch.as_tensor(target_grid, dtype=torch.float32).cpu()
    if len(states) != len(source) or not bool((source[:-1] > source[1:]).all()):
        raise ValueError("Expected one state per strictly descending sigma")
    if not bool((target[:-1] > target[1:]).all()) or target[0] != source[0] or target[-1] != source[-1]:
        raise ValueError("Student and teacher must share endpoint sigmas")
    result, brackets = [], []
    for sigma in target:
        exact = (source == sigma).nonzero().flatten()
        if len(exact):
            index = int(exact[0])
            result.append(states[index].float().clone())
            brackets.append(dict(left=index, right=index, fraction=0.0))
        else:
            index = int(((source[:-1] > sigma) & (source[1:] < sigma)).nonzero()[0])
            fraction = float((source[index] - sigma) / (source[index] - source[index + 1]))
            result.append(torch.lerp(states[index].float(), states[index + 1].float(), fraction))
            brackets.append(dict(left=index, right=index + 1, fraction=fraction))
    return result, brackets


def make_targets(trajectory, final, video_sigmas, audio_sigmas, receipt):
    from smd import sigma_grids

    if receipt["arm"] != "native50" or receipt["task"] != "t2va" or receipt["executed_steps"] != 50:
        raise ValueError("Recovery supervision requires the unadapted native 50-step T2VA teacher")
    if len(trajectory) != 50:
        raise ValueError("Incomplete native trajectory")
    grids = sigma_grids("cpu")
    aligned, brackets = [], []
    for modality, source_grid, target_grid in zip(range(2), (video_sigmas, audio_sigmas), grids):
        states = [pair[modality] for pair in trajectory] + [final[modality]]
        values, weights = interpolate_states(states, source_grid, target_grid)
        aligned.append(values)
        brackets.append(weights)
    return dict(
        format="h3_native50_to_smd8_trajectory_v1",
        teacher=receipt,
        video_sigmas=grids[0],
        audio_sigmas=grids[1],
        states=[list(pair) for pair in zip(*aligned)],
        interpolation_brackets=brackets,
        supervision="Native50 offline Euler trajectory, independently interpolated at the exact SMD8 modality grids",
    )
