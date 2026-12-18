# Squirrel Scanner

[![Licence: AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-blue.svg)](LICENSE)

Squirrel Scanner finds red squirrels in camera-trap footage. I built it for red squirrel monitoring on Brownsea Island, where going through thousands of trail camera clips by hand takes up a lot of time.

**[Try the demo in your browser](https://huggingface.co/spaces/Rollins-Edeh/Squirrel_Scanner)**: no install needed, and your files stay on your computer.

![Red squirrels detected in trail camera footage, by day and at night](docs/images/detections.jpg)

You point it at a folder of videos or photos and it picks out the ones with squirrels in them. It follows each squirrel through the clip, so you can play it back with the box moving with the animal, and anything it isn't sure about goes into a short review queue for a person to check.

![A red squirrel tracked down a tree at night](docs/images/tracking.gif)

## The app

It runs on an ordinary Windows laptop (no graphics card needed), or as a web page where the model runs in your browser and your files never leave your computer. As well as finding squirrels, it can:

- produce a printable report with every sighting, by camera, date and time of day
- export sightings as CSV or GeoJSON for ArcGIS
- sort the footage into folders
- save the answers from the review queue as labelled images for training the next model
- flag other wildlife and blur people, using Microsoft's [MegaDetector](https://github.com/microsoft/MegaDetector)

## The pipeline

The model is a [YOLO](https://github.com/ultralytics/ultralytics) detector trained on labelled camera-trap images from Roboflow. The pipeline merges datasets, trains and evaluates models, and exports the best one for the app. It can pick up an interrupted run where it left off, and shows where the model goes wrong so the next round of labelling can focus there.

Details are in [docs/APP_GUIDE.md](docs/APP_GUIDE.md) and [docs/TRAINING.md](docs/TRAINING.md).

## Licence

[AGPL-3.0](LICENSE), the same as Ultralytics YOLO and MegaDetector v6, which this project builds on.
