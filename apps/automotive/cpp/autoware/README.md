# AUTOWARE EgoLanes + AutoSpeed C++ Demo

Runs EgoLanes and AutoSpeed concurrently with DXRT `RunAsync()` from one video
frame and composites both results into one Qt5 fullscreen view.

```bash
./build.sh
./build/autoware_demo -v ../egolanes/yolopv2.mp4
```

Useful options:

```text
--egolanes-model PATH
--autospeed-model PATH
-v, --video PATH
-s, --save PATH
-q, --queue-size N
--opencv-threads N
--loop
--max-frames N
--no-display
--benchmark-only
```

The defaults resolve models from `workspace/models/automotive` first and then
fall back to the sibling standalone demo directories. OpenCV is limited to one
worker thread by default to avoid oversubscribing a four-core Raspberry Pi host.
