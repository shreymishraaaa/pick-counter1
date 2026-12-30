# Progress

| Phase | Built | Checked how | Still open |
|---|---|---|---|
| 1 Video input | yes | MP4 and webcam in the real app (camera picker, 30 FPS live); unreachable cameras and web page links refused; MOV/AVI tests; HTTP stream; reconnect test | USB, real RTSP camera |
| 2 Detection | yes | Real inference on 7 clips | **Pilot model only knows its two training scenes** |
| 3 Carried bags | yes | Rule tests | Real footage; pose option never run on carried bags |
| 4 Tracking | yes | ID switch, handover, overlap, stolen-ID tests | Real footage |
| 5 Lines and zones | yes | Rule tests; line drawn in the browser | Drawing zones in the browser |
| 6 Expected vs actual | yes | 500/480 example, tests and browser | |
| 7 Dashboard | yes | Driven in Chrome | |
| 8 Database, reports, recovery | yes | Tests on PostgreSQL | Long sessions |
| 9 Training | yes | Pilot model trained on 2 clips, see below | **More labelled scenes**; Roboflow import and Colab not run |
| 10 Performance, tests | partly | Speed table in README | Accuracy, low light, hours-long run |

Next step: record real loading and unloading from the final camera position and label it.

## Pilot model (29 December 2026)

Trained on 77 labelled frames (1,679 bag boxes) from two clips, plus 24 frames without sacks. Labels were made with AI help and corrected by eye.

| Test | Bags counted | Meaning |
|---|---|---|
| Installed model, conveyor clip | 9 of 9 | Seen in training, so optimistic |
| Installed model, truck clip | 0 of 7, plus 2 for review | Seen in training; clip is sped up |
| Trained on truck clip only, tested on conveyor clip | 0 of 9 (bag mAP50 0.08) | Honest result on a new scene |
| Trained on conveyor clip only, tested on truck clip | 0 of 7 (bag mAP50 0.01) | Honest result on a new scene |

Conclusion: two clips are far too few. The model does not yet work on scenes it was not trained on.

## Second training set (29 December 2026)

Nine more clips added. 284 pictures, 2,838 bag boxes, 14 clips (10 with bags; the rest teach what is not a bag). Labels: marked by eye with AI help on 32 key frames, extended by a helper model, then checked and corrected by eye. Packed areas where single bags cannot be told apart are blurred. Google Colab training has not been run.

## Installed model (30 December 2026)

`runs/bags/second_heldout`, 15 epochs from the pilot model on 11 clips; telescopic, white_feed and fast_team were kept out. Old model: `models/bag_pilot_backup.pt`.

| Test | Pilot | New |
|---|---|---|
| Unseen clips: share of bags found / mAP50 | 21% / 0.32 | 38% / 0.57 |
| load_conveyor (in training) | 9 of 9 | 9 of 9 |
| plant_track (in training for the new model) | 2 of 6, 1 for review | 5 of 6 |
| unload_truck (in training) | 0 of 7, 2 for review | 2 of 7, 2 for review |

Still not reliable on new scenes. Counting rule fixed: a bag passing just over the end of a short line is now counted (`line_end_bag_diag`).
