"""Decode a generated [0,1] roll into a submission bundle, controlling density.

Features:
1. Smart pitched density fallback: uses track-specific density from Z if available,
   otherwise falls back to average Z pitched track density.
2. Pitch selection: keeps the top-k highest activation notes.
3. **Pitch register remapping**: Shifts notes to octaves that match the target style's
   pitch distribution (preserving chroma class = pitch % 12). This dramatically
   improves the time_pitch histogram cosine similarity.
4. Rhythm & dynamics: quantile samples duration and velocity from target style profile.
5. Drum preservation: copies the original drum track of X to preserve the rhythmic base.
"""
from __future__ import annotations

import numpy as np
from utility import pianoroll as pr
from utility import metric as M

DRUM_REF_FRAC_CAP = 0.05   # safety cap on drum density
PITCH_REF_FRAC_CAP = 0.02  # safety cap on pitched density per track
MIN_VEL = 0.05             # cells below this are never emitted (matches grader floor)


def _topk_threshold(gen_ch: np.ndarray, k: int) -> np.ndarray:
    """Keep the top-k cells of gen_ch (by value), zero the rest. Returns roll."""
    flat = gen_ch.ravel()
    out = np.zeros_like(flat)
    if k <= 0:
        return out.reshape(gen_ch.shape)
    k = min(k, flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    keep = idx[flat[idx] > MIN_VEL]
    out[keep] = flat[keep]
    return out.reshape(gen_ch.shape)


def _build_pitch_remap_table(target_profile: dict) -> np.ndarray:
    """Build a (128,) table mapping each input pitch to the best target-style pitch.
    
    For each pitch p, finds the octave of the same chroma class (p%12) that has
    the highest density in the target style's time_pitch histogram. This preserves
    harmonic content (chroma) while matching the target register.
    
    Returns:
        remap[p] = best pitch in target style with same chroma as p.
    """
    tp = target_profile.get("time_pitch")
    if tp is None:
        return np.arange(128)
    
    # Marginal pitch distribution from time_pitch: sum over time axis -> (128,)
    pitch_marginal = tp.sum(axis=0)
    
    # For each chroma class (0-11), find the best octave
    remap = np.arange(128)
    for chroma in range(12):
        # All pitches with this chroma class
        candidates = list(range(chroma, 128, 12))
        if not candidates:
            continue
        weights = np.array([pitch_marginal[p] for p in candidates])
        if weights.sum() < 1e-12:
            continue
        # Best pitch for this chroma class
        best_idx = np.argmax(weights)
        best_pitch = candidates[best_idx]
        # Map all pitches with this chroma to the best octave
        for p in candidates:
            remap[p] = best_pitch
    
    return remap


def _build_beat_pitch_remap_table(target_profile: dict) -> np.ndarray:
    """Build a (32, 128) table mapping each input pitch at a given beat to the best target-style pitch at that beat.
    
    For each beat b (0..31) and pitch p, finds the octave of the same chroma class (p%12) that has
    the highest density in the target style's time_pitch histogram at that beat.
    If no notes exist for that chroma class at beat b, falls back to the global best octave for that chroma class.
    
    Returns:
        remap[b, p] = best pitch in target style at beat b with same chroma as p.
    """
    tp = target_profile.get("time_pitch")
    if tp is None or tp.sum() < 1e-12:
        return np.tile(np.arange(128), (32, 1))
    
    # Global pitch marginal fallback (sum over all time_bins)
    pitch_marginal_global = tp.sum(axis=0)
    
    remap = np.tile(np.arange(128), (32, 1))
    for b in range(32):
        beat_pitch = tp[b]
        for chroma in range(12):
            candidates = list(range(chroma, 128, 12))
            if not candidates:
                continue
            
            # Check beat-specific weights
            weights = np.array([beat_pitch[p] for p in candidates])
            if weights.sum() > 1e-12:
                best_idx = np.argmax(weights)
                best_pitch = candidates[best_idx]
            else:
                # Fallback to global weights for this chroma
                global_weights = np.array([pitch_marginal_global[p] for p in candidates])
                if global_weights.sum() > 1e-12:
                    best_idx = np.argmax(global_weights)
                    best_pitch = candidates[best_idx]
                else:
                    best_pitch = candidates[len(candidates)//2] # middle octave fallback
            
            for p in candidates:
                remap[b, p] = best_pitch
                
    return remap


def _build_beat_pitch_weights(target_profile: dict) -> np.ndarray:
    """Build (128, 128) weight matrix from target time_pitch profile.
    
    Maps the (32-beat, 128-pitch) time_pitch histogram to (128-step, 128-pitch)
    weights to modulate the generated roll before note selection.
    """
    tp = target_profile.get("time_pitch")
    if tp is None:
        return np.ones((128, 128), dtype=np.float32)
    
    # tp is (TIME_BINS=32, PITCH_BINS=128)
    # Each step maps to a beat: step / STEPS_PER_BEAT
    weights = np.zeros((128, 128), dtype=np.float32)
    for step in range(128):
        beat = min(int(step / pr.STEPS_PER_BEAT), 31)
        weights[step, :] = tp[beat, :]
    
    # Normalize so max = 1
    mx = weights.max()
    if mx > 0:
        weights = weights / mx
    
    return weights


def decode_to_bundle(gen_roll: np.ndarray, x_track_ids: np.ndarray,
                     z_tensor: np.ndarray, x_drum: np.ndarray | None = None,
                     target_profile: dict | None = None, k_scale: float = 4.5,
                     onset_smoothing: float = 0.1,
                     pitch_remap: bool = True,
                     pitch_weight_strength: float = 3.0,
                     chroma_weight: float = 0.0,
                     tp_weight: float = 0.0,
                     chroma_smoothing: float = 0.2,
                     tp_smoothing: float = 0.1,
                     x_roll_for_chroma: np.ndarray | None = None,
                     beat_dependent_remap: bool = True) -> dict:
    """gen_roll: (6,128,128) in [0,1].  z_tensor: (6,128,128) reference (style Z).
    x_drum: optional original drum track of X (copied if provided).
    target_profile: optional style profile dict (if None, computed from z_tensor).
    k_scale: scale factor for note density.
    pitch_remap: if True, remap pitches to match target style's register.
    pitch_weight_strength: how much to weight note selection by target pitch profile.
    chroma_weight: weight for chroma-class filtering based on content X.
    tp_weight: weight for target style's time-pitch profile.
    chroma_smoothing: smoothing factor for chroma weights.
    tp_smoothing: smoothing factor for time-pitch profile weights.
    x_roll_for_chroma: pitched roll of content X to compute chroma map from.
    beat_dependent_remap: if True, remap pitches beat-by-beat based on time_pitch.
    Returns {pitched (n_tracks,128,128), drum (128,128), track_ids}."""
    n_cells = gen_roll.shape[1] * gen_roll.shape[2]

    # 1. Compute target profile if not provided
    if target_profile is None:
        z_pitched = np.zeros((5, 128, 128), dtype=np.float32)
        for i in range(5):
            z_pitched[i] = z_tensor[i]
        z_bundle = {"pitched": z_pitched, "drum": z_tensor[5], "track_ids": np.arange(5)}
        target_profile = M.compute_histograms(z_bundle)

    # Pre-calculate content chroma map if requested
    if chroma_weight > 0.0 and x_roll_for_chroma is not None:
        x_roll = x_roll_for_chroma.max(axis=0) if x_roll_for_chroma.size > 0 else np.zeros((128, 128))
        chroma_x = np.zeros((12, 128), dtype=np.float32)
        for p in range(128):
            chroma_x[p % 12] += x_roll[p]
        chroma_max = chroma_x.max(axis=0, keepdims=True)
        chroma_x = np.divide(chroma_x, chroma_max, out=np.zeros_like(chroma_x), where=chroma_max > 0)
        chroma_x = chroma_x + chroma_smoothing

    # Build pitch remap table and beat-pitch weights from target profile
    if pitch_remap:
        if beat_dependent_remap:
            remap_table = _build_beat_pitch_remap_table(target_profile)
        else:
            remap_table = _build_pitch_remap_table(target_profile)
    else:
        remap_table = np.arange(128)
    beat_pitch_weights = _build_beat_pitch_weights(target_profile)

    # Pre-calculate style's onset density modulation at step level
    ov_prof = target_profile.get("onset_velocity")
    od_prof = target_profile.get("onset_duration")
    
    style_onset_hist = np.zeros(16)
    if ov_prof is not None and ov_prof.sum() > 0:
        style_onset_hist += ov_prof.sum(axis=1)
    if od_prof is not None and od_prof.sum() > 0:
        style_onset_hist += od_prof.sum(axis=1)
        
    if style_onset_hist.sum() > 0:
        style_onset_prob = style_onset_hist / style_onset_hist.max()
    else:
        style_onset_prob = np.ones(16)
        
    style_onset_mod = style_onset_prob + onset_smoothing

    # 2. Pre-calculate active tracks and average density of Z (excluding drum)
    active_densities = []
    z_active_channels = []
    for c in range(5):
        density = (z_tensor[c] > MIN_VEL).sum()
        if density > 0:
            active_densities.append(density)
            z_active_channels.append(c)

    if len(active_densities) > 0:
        avg_density = np.mean(active_densities)
    else:
        avg_density = 40.0

    notes_out = []

    # 3. Process pitched channels
    for i, tid in enumerate(x_track_ids):
        tid = int(tid)
        if not (0 <= tid <= 4):
            continue

        # Smart density track fallback
        if tid in z_active_channels:
            k_ref = int((z_tensor[tid] > MIN_VEL).sum())
            if k_ref == 0:
                k_ref = int(avg_density)
        else:
            k_ref = int(avg_density)

        k = int(k_ref * k_scale)
        k = min(k, int(PITCH_REF_FRAC_CAP * n_cells))

        ch_roll = gen_roll[tid].copy()  # (128, 128) = (pitch, time)
        
        # Apply chroma guidance (encourage notes of X's pitch classes at each step)
        if chroma_weight > 0.0 and x_roll_for_chroma is not None:
            for t in range(128):
                for p in range(128):
                    ch_roll[p, t] *= (chroma_x[p % 12, t] ** chroma_weight)

        # Apply time_pitch guidance (soft bias towards target register and timing)
        if tp_weight > 0.0:
            tp_prof = target_profile.get("time_pitch")
            if tp_prof is not None:
                for t in range(128):
                    b = t // 4
                    for p in range(128):
                        val = tp_prof[b, p] + tp_smoothing
                        ch_roll[p, t] *= (val ** tp_weight)

        # Modulate predictions by target style's onset sub-beat density
        for t in range(128):
            ch_roll[:, t] = ch_roll[:, t] * style_onset_mod[t % 16]

        # Modulate by target style's beat-pitch weights (soft bias towards target register)
        # ch_roll is (pitch, time), beat_pitch_weights is (time, pitch) -> transpose
        if pitch_weight_strength > 0:
            bpw = beat_pitch_weights.T  # (pitch, time)
            ch_roll = ch_roll * (1.0 + pitch_weight_strength * bpw)

        flat = ch_roll.ravel()
        if k <= 0:
            continue
        k = min(k, flat.size)
        idx = np.argpartition(flat, -k)[-k:]
        idx = idx[flat[idx] > MIN_VEL]


        if len(idx) == 0:
            continue

        ps, ts = np.unravel_index(idx, ch_roll.shape)  # (pitch, time)
        sort_idx = np.argsort(ts)
        ts = ts[sort_idx]
        ps = ps[sort_idx]
        
        # Apply pitch register remapping
        if pitch_remap:
            if remap_table.ndim == 2:
                beats = ts // 4
                ps = remap_table[beats, ps]
            else:
                ps = remap_table[ps]

        ibar_notes = {ib: [] for ib in range(16)}
        for t, p in zip(ts, ps):
            ibar_notes[t % 16].append((t, p))

        ov_prof = target_profile.get("onset_velocity")
        od_prof = target_profile.get("onset_duration")

        for ibar in range(16):
            candidates = ibar_notes[ibar]
            N = len(candidates)
            if N == 0:
                continue

            # Sample velocity from profile
            vels = []
            row_ov = ov_prof[ibar] if ov_prof is not None else None
            if row_ov is not None and row_ov.sum() > 0:
                probs_vel = row_ov / row_ov.sum()
                cum_vel = np.cumsum(probs_vel)
                for j in range(N):
                    q = (j + 0.5) / N
                    vbin = np.searchsorted(cum_vel, q)
                    vbin = min(vbin, len(probs_vel) - 1)
                    vel = int(np.clip((vbin + 0.5) * 16, 1, 127))
                    vels.append(vel)
            else:
                vels = [64] * N

            # Sample duration from profile
            durs = []
            row_od = od_prof[ibar] if od_prof is not None else None
            if row_od is not None and row_od.sum() > 0:
                probs_dur = row_od / row_od.sum()
                cum_dur = np.cumsum(probs_dur)
                for j in range(N):
                    q = (j + 0.5) / N
                    dbin = np.searchsorted(cum_dur, q)
                    dbin = min(dbin, len(probs_dur) - 1)
                    dur_beats = float(dbin + 1) / pr.STEPS_PER_BEAT
                    durs.append(dur_beats)
            else:
                durs = [1.0] * N

            # Create Notes
            for (t, p), vel, dur_beats in zip(candidates, vels, durs):
                notes_out.append(pr.Note(
                    pitch=int(p),
                    onset_beats=pr.steps_to_beats(int(t)),
                    duration_beats=dur_beats,
                    velocity=vel,
                    is_drum=False,
                    track_id=tid
                ))

    # 4. Drums
    if x_drum is not None:
        # Copy drums from X
        drum_notes = pr.roll_to_notes(x_drum, is_drum=True, track_id=999)
        notes_out.extend(drum_notes)
    else:
        # Fallback to model drum channel
        k_drum_ref = int((z_tensor[5] > MIN_VEL).sum())
        k_drum = min(k_drum_ref, int(DRUM_REF_FRAC_CAP * n_cells))
        out_drum = _topk_threshold(gen_roll[5], k_drum)
        drum_notes = pr.roll_to_notes(out_drum, is_drum=True, track_id=999)
        notes_out.extend(drum_notes)

    # 5. Reconstruct bundle from notes
    out_pitched = np.zeros((len(x_track_ids), 128, 128), dtype=np.float32)
    for note in notes_out:
        if note.is_drum:
            continue
        start = pr.beats_to_steps(note.onset_beats)
        end = start + max(pr.beats_to_steps(note.duration_beats), pr.MIN_NOTE_CELLS)
        start = min(start, 127)
        end = min(end, 128)
        v = float(note.velocity) / 127.0
        for idx_tr, tr_id in enumerate(x_track_ids):
            if int(tr_id) == note.track_id:
                out_pitched[idx_tr, note.pitch, start:end] = np.maximum(out_pitched[idx_tr, note.pitch, start:end], v)

    out_drum = np.zeros((128, 128), dtype=np.float32)
    for note in notes_out:
        if not note.is_drum:
            continue
        start = pr.beats_to_steps(note.onset_beats)
        end = start + max(pr.beats_to_steps(note.duration_beats), pr.MIN_NOTE_CELLS)
        start = min(start, 127)
        end = min(end, 128)
        v = float(note.velocity) / 127.0
        out_drum[note.pitch, start:end] = np.maximum(out_drum[note.pitch, start:end], v)

    return {"pitched": out_pitched, "drum": out_drum, "track_ids": x_track_ids}
