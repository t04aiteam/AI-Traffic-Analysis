# Tracker benchmark: SORT, DeepSORT, ByteTrack

This benchmark answers two questions about `TRACKER=sort|deepsort|bytetrack` (commit 7a57abb):

- **Q1.** Is the scipy + numpy port of ByteTrack's matching (`tracking/bytetrack/matching.py`) slower than the original lap + cython_bbox code, and does it change the tracks?
- **Q2.** Which tracker tracks vehicles best on this repo's data, and at what cost?

Every number is in `results.json`, with the CPU, library versions and load average of its run. The `commit` field there is 7a57abb, the main commit that holds the tracker code and these scripts. The runs were made on the feature branch before its squash (3c7203c plus the then-uncommitted scripts); `git diff 3c7203c 7a57abb -- tracking utils/traffic_analysis.py main.py` is empty, and rerunning steps 2 and 3 at 7a57abb reproduced every non-timing value (2026-12-17). The tables below are printed by `scripts/tracking_tables.py`.

## Answers

- **Q1.** The port gives the same tracks. On 53,162 real frames, both feeds and three passes, no frame has a different track id or box. The port makes ByteTrack 15% to 18% slower: 0.97 ms per frame against 0.84 ms (measured). That is about 0.13 ms on a frame whose detection takes about 45 ms, so the whole pipeline slows by about 0.3%. Matching takes about a quarter of ByteTrack's time; the Kalman update takes most of the rest (cProfile, inferred share).
- **Q2.** ByteTrack is the better default. On real video it creates 46% fewer track ids than SORT, reports tracks for a median 34 frames against 11, and has 251 likely id switches against 4,540 (proxies). On synthetic ground truth it has 6.4 id switches per sequence against 76.8 for SORT and 39.6 for DeepSORT, and the best IDF1 (0.76). DeepSORT has a higher synthetic MOTA (0.75 against 0.70). On 6 real clips it keeps tracks the longest (median 72.5 frames against 31), but its share of likely id switches is higher (9.5% against 6.0%), and it costs 96 to 837 ms per frame on one CPU thread. ByteTrack costs about 1 ms. Lowering the detector threshold so that ByteTrack gets detections down to 0.1 (`bytetrack_lowconf`) is better again on every synthetic score (MOTA 0.80, IDF1 0.85, 3.2 switches), but it needs `VEHICLE_CONF=0.1`. That setting also changes what `/predict` reports as vehicles, so it is a separate decision.

## Data

- **Real.** 31 overhead clips (`data/overhead/IMG_*.mov`, without `IMG_2047_first3s.mov`, a cut of IMG_2047): 53,162 frames, 1080 x 1920, about 60 fps. The clips contain real plates, so they are read only on this Mac. This folder holds only boxes, scores, track ids and aggregate numbers. There is no ground truth.
- **Synthetic.** `scripts/synth_tracking.py` makes overhead road sequences from fixed seeds: 1080 x 1920, 60 fps, 900 frames, 19 to 29 vehicles each. It reads no real data.

## How to rerun

Set the environment once:

```bash
export UV_PROJECT_ENVIRONMENT=/Volumes/Crucial/AI/DATASETS/LIPLA/AI-Traffic-Analysis/.venv
```

1. **Detection cache** (45 minutes on the M1 GPU). This step runs the production vehicle detector at confidence 0.1 and writes `overhead_dets/<video>.npz` and `overhead_dets/manifest.json`. A cached video is skipped, so a stopped run resumes. Before caching, the step checks two things. MPS boxes must match CPU boxes on 60 frames (at most 0.003 px apart, all counts equal). Detections at 0.1 kept at >= 0.6 must equal detections at 0.6 (identical on 60 frames). Run MPS outside the sandbox.

   ```bash
   uv run --no-sync python scripts/cache_vehicle_detections.py \
       --glob '/Volumes/Crucial/AI/DATASETS/LIPLA/data/overhead/IMG_*.mov' \
       --exclude IMG_2047_first3s.mov --out evals/tracking/overhead_dets --device mps --verify-frames 60
   ```

2. **Real-video comparison** (4 minutes without DeepSORT; DeepSORT took about 1 hour for 6 videos on one thread):

   ```bash
   uv run --no-sync python scripts/bench_trackers.py --videos /Volumes/Crucial/AI/DATASETS/LIPLA/data/overhead \
       --arms sort bytetrack bytetrack_lowconf
   uv run --no-sync python scripts/bench_trackers.py --videos /Volumes/Crucial/AI/DATASETS/LIPLA/data/overhead \
       --names IMG_2044 IMG_2048 IMG_2053 IMG_2057 IMG_2069 IMG_2073 --section real_video_deepsort_subset
   ```

3. **Synthetic ground truth** (16 minutes; motmetrics is not a project dependency):

   ```bash
   uv run --no-sync --with motmetrics python scripts/synth_tracking.py --seeds 0 1 2 3 4
   ```

4. **Q1 matching speed** (12 minutes; lap and cython_bbox are not project dependencies):

   ```bash
   git show 222228e:tracking/bytetrack/matching.py > $TMPDIR/orig_matching.py
   uv run --no-sync --with lap --with cython-bbox python scripts/bench_bytetrack_matching.py \
       --original $TMPDIR/orig_matching.py --passes 3
   ```

5. Print the tables with `uv run --no-sync python scripts/tracking_tables.py`.

## How the trackers are fed

Each arm builds its tracker with `TrafficAnalysisService._init_tracker` and calls it through `_update_tracker`, with the detections in ultralytics `Boxes`. The constructor arguments and calls are therefore the ones production uses. Every frame is fed, as `process_frame` does at the default `frame_stride=1`. As in production, a tracker exception counts as a frame with no tracks. The scripts count these exceptions; there were none.

| arm | tracker | detections fed |
|---|---|---|
| sort | `Sort()`: max_age 1, min_hits 3, IoU 0.3 | score >= 0.6 (production `VEHICLE_CONF`) |
| deepsort | `DeepSort(ckpt.t7, max_dist 0.2, max_age 70, n_init 3, nn_budget 100)` | score >= 0.6 |
| bytetrack | `ByteTrackAdapter()`: track_thresh 0.5, buffer 30 at frame_rate 30, match 0.8 | score >= 0.6 |
| bytetrack_lowconf | the same ByteTrack | score >= 0.1 (needs `VEHICLE_CONF=0.1`) |

The detection cache stores the detector's boxes at confidence 0.1. Keeping the boxes at >= 0.6 gives the same boxes as running the detector at 0.6, because NMS never lets a lower score suppress a higher one. Step 1 checks this on 60 frames.

## Q1: original matching against the port

Micro timings use n x n inputs. "iou cost" is 1 - IoU of n track boxes against the same boxes jittered and shuffled, which is what the tracker sees. "uniform cost" uses random costs. Each row is the median of 7 rounds, with original and port alternating, and the warm-up excluded. Times are microseconds per call.

| op | n x n | original us (range) | port us (range) | port / original |
|---|---|---|---|---|
| linear_assignment[iou cost] | 5 | 15.39 (13.76-20.64) | 40.1 (39.24-44.42) | 2.61 |
| linear_assignment[uniform cost] | 5 | 14.76 (13.72-17.65) | 40.55 (39.53-49.85) | 2.75 |
| ious | 5 | 0.9 (0.88-1.0) | 19.23 (19.17-40.69) | 21.37 |
| iou_distance | 5 | 3.43 (3.09-7.23) | 25.43 (21.57-71.89) | 7.41 |
| linear_assignment[iou cost] | 20 | 22.81 (22.15-36.42) | 47.23 (46.26-66.16) | 2.07 |
| linear_assignment[uniform cost] | 20 | 22.42 (22.03-25.66) | 50.22 (48.97-60.36) | 2.24 |
| ious | 20 | 1.72 (1.71-1.82) | 22.34 (22.15-26.27) | 12.99 |
| iou_distance | 20 | 7.13 (6.99-10.49) | 28.54 (27.91-30.24) | 4.0 |
| linear_assignment[iou cost] | 50 | 53.25 (52.09-60.7) | 88.04 (81.48-126.46) | 1.65 |
| linear_assignment[uniform cost] | 50 | 140.0 (138.23-144.29) | 113.58 (112.89-123.1) | 0.81 |
| ious | 50 | 5.87 (5.67-6.3) | 38.62 (37.95-49.57) | 6.58 |
| iou_distance | 50 | 17.98 (17.51-19.14) | 50.44 (50.14-56.05) | 2.81 |
| linear_assignment[iou cost] | 200 | 525.43 (505.97-570.07) | 702.5 (651.15-743.62) | 1.34 |
| linear_assignment[uniform cost] | 200 | 863.33 (855.32-1012.27) | 1918.94 (1888.29-2085.33) | 2.22 |
| ious | 200 | 159.94 (143.23-321.25) | 340.77 (307.22-467.07) | 2.13 |
| iou_distance | 200 | 213.25 (183.5-233.8) | 373.2 (356.26-395.06) | 1.75 |

The end-to-end test runs ByteTrack, as the service builds it, over all 31 cached videos once with each matching module. The order alternates per video and per pass. The time is for the tracker call only.

| feed | frames | passes | original ms mean / median / p95 | port ms mean / median / p95 | original s per pass | port s per pass | frames that differ |
|---|---|---|---|---|---|---|---|
| bytetrack | 53162 | 3 | 0.8444 / 0.8124 / 1.5589 | 0.9749 / 0.9375 / 1.7565 | 44.7, 44.717, 45.256 | 52.259, 51.677, 51.551 | 0 |
| bytetrack_lowconf | 53162 | 3 | 0.9341 / 0.885 / 1.7612 | 1.0991 / 1.0423 / 2.0082 | 49.176, 49.7, 50.099 | 57.485, 59.246, 58.557 | 0 |

How to read these tables:

- **The tracks are the same.** "Frames that differ" compares the int rows that the adapter returns, `(x1, y1, x2, y2, id)`, which is the output the service uses. No row differed, so no cost ties changed a match on this data. `scripts/check_bytetrack_port.py` covers ties on random inputs; when a tie occurs, the two codes can pick different matches at equal cost.
- **Why the port is slower.** A real frame has about 13 detections and a similar number of tracks, so the n = 5 to 20 rows apply. At that size, every port call pays about 20 us of numpy overhead, and the C code pays about 1 to 7 us. `linear_assignment` solves an (n+m) x (n+m) extended matrix with scipy, where `lap.lapjv` extends the matrix internally. A cProfile run over 8 videos, which is not reported as a timing, puts `iou_distance` + `linear_assignment` at about 26% of ByteTrack's time. The Kalman update (`kalman_filter.update`, scipy `cho_solve`) takes about 40%. Twice-as-slow matching at a quarter of the time predicts the measured +15% to +18%.
- **Why it does not matter.** Detection costs 44 to 48 ms per frame on the M1 GPU (`overhead_dets/manifest.json`) and more on a CPU host. The port adds 0.13 to 0.17 ms per frame, at most 0.4% of a frame.

## Q2: real video (proxies, no ground truth)

Every Q2 real-video number is a proxy. A proxy shows how the trackers differ on the same detections. It does not show which tracks are correct.

- **unique_ids**: track ids reported over all videos. Fewer ids for the same vehicles means fewer broken tracks.
- **track_len_median, track_len_p10, frac_tracks_lt_10**: the number of frames in which a track id is reported.
- **frac_births_interior**: the share of tracks first reported after frame 30 whose first box lies at least 5% inside every frame border. The camera looks down a road in perspective, so a far vehicle can be first detected mid-frame. This makes the proxy weak.
- **rebirths, frac_rebirths**: a new track first reported within 30 frames after another track's last report, with its first box at IoU >= 0.3 with that last box. This is a likely id switch: a track that came back under a new id.
- **frac_dets_covered**: the share of detections at >= 0.6 that overlap a reported track box at IoU >= 0.5.
- **ms**: tracker call time per frame, without detection. For DeepSORT it includes the appearance features.

All 31 videos, 53,162 frames, 712,955 detections at >= 0.6 (the second run is a timing rerun; its proxies match exactly):

| arm | unique_ids | track_len_median | track_len_p10 | frac_tracks_lt_10 | frac_births_interior | rebirths | frac_rebirths | frac_dets_covered | ms_median | ms_p95 | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sort | 11024 | 11.0 | 1.0 | 0.4657 | 0.6809 | 4540 | 0.4478 | 0.9118 | 1.2445 | 2.6864 | 0 |
| bytetrack | 5921 | 34.0 | 1.0 | 0.3224 | 0.5417 | 251 | 0.0491 | 0.9813 | 1.0026 | 1.9951 | 0 |
| bytetrack_lowconf | 5591 | 66.0 | 5.0 | 0.1739 | 0.51 | 202 | 0.0423 | 0.9848 | 1.2169 | 2.4105 | 0 |

Timing rerun: sort 1.02 / 2.56 ms, bytetrack 0.83 / 1.69 ms, bytetrack_lowconf 1.08 / 2.22 ms (median / p95).

DeepSORT is too slow on one CPU thread to run on all clips, so all four arms also ran on 6 clips: every fourth clip by name, without the two of them that run over 2,500 frames (IMG_2065, IMG_2085). The 6 clips are IMG_2044, 2048, 2053, 2057, 2069 and 2073. That is 8,407 frames. The DeepSORT arm spent 48 minutes in the tracker.

| arm | unique_ids | track_len_median | track_len_p10 | frac_tracks_lt_10 | frac_births_interior | rebirths | frac_rebirths | frac_dets_covered | ms_median | ms_p95 | errors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sort | 1513 | 13.0 | 1.0 | 0.4442 | 0.5991 | 567 | 0.4178 | 0.9043 | 0.7525 | 2.007 | 0 |
| deepsort | 666 | 72.5 | 5.0 | 0.1712 | 0.2892 | 51 | 0.0951 | 0.971 | 183.8214 | 997.5685 | 0 |
| bytetrack | 896 | 31.0 | 1.0 | 0.3438 | 0.4053 | 45 | 0.06 | 0.9777 | 0.6576 | 1.3757 | 0 |
| bytetrack_lowconf | 856 | 58.0 | 4.0 | 0.1939 | 0.3838 | 33 | 0.0462 | 0.9816 | 0.7453 | 1.624 | 0 |

On real video DeepSORT keeps tracks the longest. It reports the fewest ids, its median track is 72.5 frames, and it has the fewest interior births. Part of that comes from `max_age=70`: a lost track may come back up to 70 frames later, against 30 for ByteTrack. Its rate of likely id switches is higher than ByteTrack's (9.5% of births against 6.0%). The proxies cannot tell whether DeepSORT's longer tracks follow one vehicle or join two. On the synthetic data, where the truth is known, DeepSORT switches ids 6 times as often as ByteTrack. Its tracker time per frame grows with the number of detections, from a median of 96 ms on IMG_2044 to 837 ms on IMG_2053.

## Q2: synthetic ground truth

The generator (`scripts/synth_tracking.py`) draws a road with four lanes, two in each direction, at per-lane speeds of 7 and 9 px per frame (±10%). Vehicles turn gently, at most 0.0008 rad per frame. About 30% of vehicles are cross traffic that drives over the main flow at random depth and occludes it. In the `mixed` scenario the simulated detector:

- misses a box 8% of the time, and 90% of the time when the box is more than half covered;
- adds box jitter with a standard deviation of 3% of the box size;
- adds about 0.4 false positives per frame;
- puts a vehicle into a low-score stretch (true box scored 0.1 to 0.4) with probability 0.02 per frame and takes it out with probability 0.08 per frame, so the vehicle spends about 20% of its frames in that state;
- lowers the score of an occluded box.

The `clean` scenario turns all of these faults off and checks the scoring: every tracker must score near 1 there, and does. Scores come from motmetrics with a match at IoU >= 0.5, as the mean ± standard deviation over 5 seeds. A ground-truth box counts when at least 30% of the vehicle is in the frame.

| scenario | arm | mota | idf1 | num_switches | num_fragmentations | mostly_tracked | mostly_lost | precision | recall | ms median |
|---|---|---|---|---|---|---|---|---|---|---|
| mixed | sort | 0.523 ± 0.0196 | 0.3517 ± 0.0341 | 76.8 ± 12.6965 | 257.8 ± 24.8737 | 0.2 ± 0.4472 | 0.2 ± 0.4472 | 1.0 ± 0.0 | 0.539 ± 0.0184 | 0.3878 |
| mixed | deepsort | 0.7487 ± 0.0216 | 0.6873 ± 0.0482 | 39.6 ± 8.6197 | 115.2 ± 19.8796 | 9.8 ± 1.7889 | 0.2 ± 0.4472 | 0.9921 ± 0.0025 | 0.763 ± 0.0194 | 77.3745 |
| mixed | bytetrack | 0.7024 ± 0.0191 | 0.7621 ± 0.0277 | 6.4 ± 2.9665 | 367.8 ± 40.9353 | 4.4 ± 1.8166 | 0.0 ± 0.0 | 0.9989 ± 0.0011 | 0.7044 ± 0.0182 | 0.3796 |
| mixed | bytetrack_lowconf | 0.798 ± 0.0209 | 0.8468 ± 0.0216 | 3.2 ± 1.3038 | 313.0 ± 35.623 | 14.6 ± 3.3615 | 0.0 ± 0.0 | 0.9994 ± 0.0009 | 0.7992 ± 0.0204 | 0.4379 |
| clean | sort | 0.9849 ± 0.001 | 0.9924 ± 0.0005 | 0.0 ± 0.0 | 0.0 ± 0.0 | 26.0 ± 2.1213 | 0.2 ± 0.4472 | 1.0 ± 0.0 | 0.9849 ± 0.001 | 0.6061 |
| clean | deepsort | 0.9854 ± 0.0014 | 0.9245 ± 0.0326 | 2.2 ± 1.3038 | 0.0 ± 0.0 | 26.2 ± 2.1679 | 0.0 ± 0.0 | 0.9956 ± 0.0005 | 0.9901 ± 0.0008 | 126.6376 |
| clean | bytetrack | 0.995 ± 0.0003 | 0.9975 ± 0.0002 | 0.0 ± 0.0 | 0.0 ± 0.0 | 26.4 ± 1.8166 | 0.0 ± 0.0 | 1.0 ± 0.0 | 0.995 ± 0.0003 | 0.5291 |
| clean | bytetrack_lowconf | 0.995 ± 0.0003 | 0.9975 ± 0.0002 | 0.0 ± 0.0 | 0.0 ± 0.0 | 26.4 ± 1.8166 | 0.0 ± 0.0 | 1.0 ± 0.0 | 0.995 ± 0.0003 | 0.5214 |

How to read this table:

- **ByteTrack's fragmentation count is high.** The adapter reports only the tracks matched in the current frame, so each frame without a detection breaks a track's run, even when the track keeps its id. DeepSORT also reports a track one frame after its last match.
- **DeepSORT's appearance features do not help it here.** The re-id network in `weights/tracking/deepsort/ckpt.t7` has 751 output classes, the size of the Market-1501 pedestrian set. It was trained on real images, not on these drawn shapes, so the synthetic test is unfavourable to it. Even so, it makes fewer id switches than SORT, and in `clean` it is the only tracker that switches ids at all.
- **SORT's precision is 1.0.** SORT reports a track only on frames where the track matched a detection, and only after 3 hits in a row. That makes SORT precise but keeps its recall low.

## What limits each number

- **Load.** The Mac was shared with other work during every run: a `chiban-venv` python, `unzip` and `spindump`, with a load average of 4 to 11 on 8 cores (recorded per section in `results.json`). The sides of Q1 alternate, so both sides see the same noise. In Q2, all arms run one after another on each video. Tracker times varied 15% to 20% between the two Q2 runs; the order of the arms did not change. The synthetic ms columns ran under the heaviest load (load average up to 29), so do not use them for speed.
- **One CPU thread for torch.** Every run had torch on 1 intra-op thread (`torch_threads: 1` in `results.json`), so DeepSORT's feature extraction ran on one CPU core. The service does the same on this Mac: after `import main`, torch also reports 1 thread, while a bare `import torch` reports 4. The cause is not known. A GPU host runs DeepSORT on CUDA (`use_cuda` follows the service device), so there DeepSORT is much faster than these numbers. On a CPU host they show the order of magnitude: 100 to 1,000 times SORT or ByteTrack.
- **No ground truth on real video.** The proxies show that ByteTrack keeps more tracks alive and starts fewer duplicate ids. They cannot show that a kept id belongs to the right vehicle, and a tracker that wrongly merges two vehicles would also score well on them. The synthetic test covers that gap (ByteTrack has the fewest id switches there) on data that is not real.
- **The synthetic world.** The rates of misses, low scores, false positives and occlusion are chosen by hand, not measured from the real detector. The ranking held on all 5 seeds for IDF1 and id switches; MOTA ranks DeepSORT over ByteTrack at production vconf on every seed.
- **Q1 micro rows.** These are isolated per-call costs. Only the end-to-end rows reflect a real workload, and the cProfile shares come from a profiled run, which also adds overhead.
- **Production parameters.** ByteTrack is built for 30 fps (buffer 30 frames). These clips are 60 fps, so a lost track is kept for 0.5 s. That is the shipped setting, and it was not tuned here.

## Recommendation

Make ByteTrack the default tracker (`TRACKER=bytetrack`). The evidence:

- On real video it creates 46% fewer ids than SORT and has 18 times fewer likely id switches (251 against 4,540). Its median track is 3 times longer, and it covers 98% of detections against 91%.
- On synthetic data with known identities it has about 12 times fewer id switches than SORT and 6 times fewer than DeepSORT, and the best IDF1. MOTA is 0.70, against 0.75 for DeepSORT.
- It costs about 1 ms per frame, the same as SORT, and the port adds no dependency. DeepSORT costs 2 to 3 orders of magnitude more on a CPU, and its higher MOTA does not pay for that. On a GPU host DeepSORT is cheaper, and its longer real-video tracks would then be worth checking on a few hand-labelled clips.

Lowering `VEHICLE_CONF` to feed ByteTrack's second association is worth a separate trial. It raised synthetic MOTA from 0.70 to 0.80 and halved id switches. On real video it cut short tracks from 32% to 17% and doubled the median track length. It also lets 0.1 to 0.6 boxes into everything else that reads detections, such as vehicle counts and plate crops, so it needs its own check before it ships.
