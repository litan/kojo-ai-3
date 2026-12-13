# Webcam Feed App Architecture

Webcam-based apps in `kojo-ai-3` separate native camera capture from Kojo's canvas UI and per-app vision logic. This keeps compiled Scala code decoupled from Kojo's `Picture` / `runInBackground` APIs while sharing thread management, frame swapping, and cleanup across all webcam apps.

## Layers

1. **Camera Capture Loop (`WebCamFeed`)** — *compiled Scala (`kojo-ai`)*
   - File: `src/main/scala/net/kogics/kojo/webcam/WebCamFeed.scala`
   - Opens `OpenCVFrameGrabber(device)`, throttles frames to `fps`, yields each frame as an OpenCV `Mat`, responds to `stopCapture()` or thread interruption (`Thread.sleep(0)`), and always stops/releases the grabber in `finally`.
   - Has no dependency on Kojo UI APIs.

2. **Background Loop, Image Conversion & Frame Swapping (`AppUi.webcamLoop`)** — *Kojo resource helper (`kojo-ai`)*
   - File: `src/main/resources/app-ui.kojo`
   - Runs `WebCamFeed.startCapture` inside `runInBackground`.
   - Converts each `Mat` to a `BufferedImage` (`matToBufferedImage`) and closes the native `Mat` immediately in `finally`.
   - Draws each returned `Picture` directly from the background thread (`drawCentered(next)` before `previous.foreach(_.erase())` to avoid flicker) — Kojo safely queues picture drawing/erasing onto the Swing EDT in order.
   - Keeps `previous` confined to the capture thread, skips drawing once stopped, erases the final frame in `finally`, and runs the one-shot `AppUi.own` cleanup plus the caller's `release` block (`model.close()`, `detector.close()`, `log.close()`).

3. **Standard UI Shell (`AppUi.webcam`)** — *Kojo resource helper (`kojo-ai`)*
   - File: `src/main/resources/app-ui.kojo`
   - Thin wrapper over `AppUi.webcamLoop` that places a standard **Stop** button underneath the caller's `Picture`.

4. **Frame Processing & `Picture` Rendering** — *`kojo-ai` helper or user app*
   - Supplied as the callback to `AppUi.webcam` or `AppUi.webcamLoop`:
     - `ImageClassifierApp.captureWebcam` (`src/main/resources/image-classifier.kojo`) — synchronous capture with **Start** (1-second delay) + **Pause** (resumable) controls, auto-stop at `count`, a post-capture **Proceed** gate after the camera is released, and clean script abort on stop.
     - `ImageClassifierApp.testWebcam` (`src/main/resources/image-classifier.kojo`) — photo + live probability bars.
     - `ObjectDetectorOps.runWebcamAlert` / `runCounterAndLog` (`src/main/resources/object-detection.kojo`) — annotated photo + alert/counts.
     - User scripts — any `BufferedImage => Picture` callback passed to `AppUi.webcam`.
   - Runs on the background capture thread so model inference does not block the Swing EDT.

## Data & Lifecycle Flow

```text
Background thread (runInBackground)
-----------------------------------
WebCamFeed.startCapture(device, fps)
  -> Mat
  -> matToBufferedImage(mat) + mat.close()
  -> onFrame(img, stop)              [app / helper logic]
  -> Picture (+ Stop button)
  -> if (!stopped):
       drawCentered(next)            [Kojo queues onto Swing EDT]
       previous.foreach(_.erase())   [Kojo queues onto Swing EDT]

Stop button click / AppUi.own / Kojo Stop
  -> stopFeed() -> stopped = true; feed.stopCapture()
  -> startCapture exits -> grabber.stop() & release()
  -> finally: previous.foreach(_.erase()); stopFeed(); release
```

## Choosing `AppUi.webcam` vs `AppUi.webcamLoop`

- Use **`AppUi.webcam(process, fps)(release)`** for standard live viewers that only need a **Stop** button.
- Use **`AppUi.webcamLoop(fps, release)(onFrame)`** when the app needs custom buttons (like **Start**) or programmatic stopping (like stopping after `count` captured photos).
