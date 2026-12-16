### solarian-sam2

<!-- Added to the AGENTS.md of every project that installs this plugin. -->

- Provides: the `sam2-tracker` service (SAM 2 click-to-track on a GPU host), the processors `Sam2BboxProcessor` and `Sam2MaskProcessor` (`from solarian_sam2 import ...`) for a `CalculatedField` that tracks an object live, and the `track` dataset op that writes `episodes/<n>/targets/<camera>.npz` (box and mask per row) for target-conditioned training.
- Config: `solarian install solarian-sam2` seeds `conf/services/bbox_tracker.yaml`. It reads the required deployment keys `bbox_tracker_execution_place` (`server` or `robot`) and `bbox_tracker_url`; add both to every deployment profile, or startup fails.
- Install the plugin on every machine of the deployment; only the GPU host needs `solarian-sam2[server]` and SAM 2 itself (`segment-anything-2-real-time`). Serve with `solarian run-service sam2-tracker --model small`.
- Tracking starts from a click: a controller handles `EventType.CLICK` with `self.start_service(event.data["module"], "bbox", point=event.data["point"])`, and `stop_service(module, "bbox")` releases it. The field reads zeros until then, and lags the image by one tracker round trip.
- For recorded data, follow the `sam2-track-episodes` skill.
