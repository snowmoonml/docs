---
title: "CUDA streams and events"
---

```lua
sm.cuda.Stream()
sm.cuda.Event(options)
sm.cuda.current_stream()
sm.cuda.default_stream()
sm.cuda.synchronize()
Stream:scope(fn, ...)
Stream:wait_stream(source)
Stream:wait_event(event)
Stream:query()
Stream:synchronize()
Stream:close()
Event:record(stream)
Event:query()
Event:synchronize()
Event:elapsed_time(finish)
Event:close()
```

CUDA work starts on the default stream. `scope` selects a stream for the
current coroutine and restores the previous selection when the callback
returns or raises. New side streams are nonblocking. Order a consumer
after its producer with `wait_stream` or a recorded event.

`Event:record()` defaults to the current stream. Create both events with
`{ timing = true }` to measure elapsed milliseconds with
`start:elapsed_time(finish)`. Query returns a completion boolean.
`sm.cuda.synchronize()` waits for device work. Stream close drains work and
releases stream resources. The default stream is owned by the runtime.
