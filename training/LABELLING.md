# Labelling guide

Use three classes in exactly this order: `person`, `bag`, `truck`.

**What to film.** Use the real camera position. Record at least 10 separate sessions covering different days, workers, bag types and light, including evening or dim light. Include workers walking back empty-handed and bag stacks with nobody near them. Aim for 1,500 or more bag boxes to start.

**Rules**
- Draw one box per physical bag, tight around the visible part. Two bags on one shoulder are two boxes.
- Label bags on the shoulder, head, back, in the hands, between two workers and on conveyors.
- Label partly hidden bags if you can see about a quarter or more.
- In a stack, label every bag you can tell apart. If you skip some, the model learns that stacked bags are background.
- Do not label backpacks, boxes, tail lights or loose plastic as bags. Pictures of these with no bag box are useful.
- A picture with nothing in it still needs an empty `.txt` file. A picture with no `.txt` is treated as not labelled and skipped.

**CVAT** (cvat.ai, or self-hosted if the footage must stay private)
1. Create a project with the three labels in the order above, then a task with the pictures in `datasets/raw/images`.
2. Optional: import the drafts from `datasets/raw/labels_draft` as "YOLO 1.1" and correct every picture.
3. Export as "YOLO 1.1" and put the `.txt` files into `datasets/raw/labels`. Do not rename files: the name shows which video a picture came from.

**Roboflow.** Create an object detection project, upload the pictures and label them. Turn off augmentation and Roboflow's own random split, export as YOLOv8, and put the label files into `datasets/raw/labels` under the original picture names.
