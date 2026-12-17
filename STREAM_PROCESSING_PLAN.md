# In-memory sensor capture and frame assembly

## Current task

Design a worker that receives camera, radar, and LiDAR readings, aligns them
into a `SensorFrame`, and hands the frame to an in-memory queue. Use mock sensor
inputs for the first implementation. Keep nuScenes, model inference, loss
calculation, persistence, and the viewer outside this task.

## Data flow

```text
Camera ──┐
Radar ───┼──> Sensor capture worker
LiDAR ───┘          |
                    v
             Align timestamps
                    |
                    v
             Assemble SensorFrame
                    |
                    v
             Bounded in-memory queue
                    |
                    v
             Future frame consumer
```

Frames and their arrays live in process memory. The queue can hold frame
references directly. There is no disk or object storage in this design and
frames are lost on process restart. Consumers and the queue must share the
same process for ordinary Python references to work.

## Sensor readings and frame assembly

Each reading carries its sensor ID, capture timestamp, data, and calibration
version. Camera data is an image, and radar and LiDAR data are arrays of points.
Preserve each sensor's original capture timestamp in the assembled frame.

Use the camera capture time as the frame reference time initially. Define a
maximum allowed difference between capture times and an assembly timeout.
When readings cannot be matched, count and report unmatched readings. Start
with a bounded buffer per sensor and use each reading at most once. The exact
matching policy and timeout can be reviewed with the mock examples.

The frame includes its ID, reference timestamp, sensor capture timestamps,
image, radar points, LiDAR points, and calibration information. Keep the
existing `SensorFrame` as the starting point and review the additions below.

## Rig coordinates and units

Define the rig origin as `(0, 0, 0)` with X forward, Y left, and Z up. Document
the physical location of the origin when the rig is specified.

For each sensor, record its position relative to the rig origin in meters and
its orientation as a rotation. Use a sensor-to-rig 4×4 transform to represent
both. Record camera intrinsics in pixels. Calibration can be shared across
frames through an immutable calibration object or version ID.

Example mounting positions in meters

| Sensor | X | Y | Z |
| --- | --- | --- | --- |
| Camera | 1.5 | 0 | 1.8 |
| LiDAR | 0 | 0 | 2.1 |
| Radar | 2.0 | 0 | 0.6 |

These are mock values. Preserve the mounting transforms for all sensors and
document whether point arrays are in sensor or rig coordinates. Prefer rig
coordinates for the assembled frame, applying each transform once. Account for
rig motion between capture times when pose data becomes available. The current
frame has `rig_to_camera`; review how to expose the other transforms and keep
the camera projection convention consistent.

## Large frames in memory

Use a bounded queue of `SensorFrame` references within the process. Avoid copying
large arrays during enqueue and dequeue. The producer must stop modifying a
frame after handing it off, including any underlying sensor buffers. Copy data
at capture only when the sensor may reuse that memory before consumption.

Estimate payload size from array `nbytes`. Track queued bytes and, where
measurable, pending assembly and in-flight consumer bytes separately. Count
shared arrays once and label the figures as estimates of payload memory.

## Submission rate and queue behavior

The frame worker submits at most one assembled frame every 0.5 seconds by
default (2 frames per second). Make the interval configurable. Use elapsed
monotonic time for rate limiting and preserve the original capture timestamps.
The worker can keep receiving sensor readings between submissions. Review how
to select the most recent aligned bundle at each submission.

Use a FIFO queue with a default capacity of 100 frames. Consumers take the
oldest queued frame first. When a new frame arrives at a full queue, remove the
oldest queued frame and append the new one. Count evictions and expose queue
depth so overload is visible. An in-flight frame has already left the queue and
is unaffected by eviction.

Keep the frame-count capacity configurable. There is no hard limit on the size
of an individual frame or on total payload bytes. Estimate memory held by
queued arrays and report a warning when it becomes dangerously large. Choose a
configurable warning threshold in bytes during review and include the estimated
usage in the warning. Warnings do not reject or resize frames. Queue capacity
limits frame count only, so large sensor payloads can still exhaust memory.

## First review

1. Agree on the frame fields, units, transforms, and timestamp convention.
2. Define mock readings with known mounting offsets and different capture times.
3. Implement capture and assembly with the configurable 0.5-second submission
   interval and FIFO handoff.
4. Verify alignment, coordinate transforms, buffer ownership, FIFO order,
   oldest-frame eviction at capacity, and memory warnings with large arrays.

The first review ends at successful in-memory handoff. Consumer processing,
loss, saving results, and UI integration can be planned in later changes.
