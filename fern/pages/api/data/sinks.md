---
title: "Collecting and counting stream sources"
---

```lua
sm.data.collect(source)
sm.data.count(source)
sm.data.first(source)
sm.data.each(source, visitor)
sm.data.reduce(source, options)
```

`collect` drains a stream source into a dense Lua array of records, and `count`
returns the number of records. Both validate `initial_cursor()`/`read(cursor)`,
require eager execution, and leave the source's open/close lifecycle to the
caller.


`first` reads one record from the initial cursor without closing the source;
`each(source, visitor)` calls `visitor(record, index)` for every record and
returns the count; `reduce(source, { initial = ..., reducer = fn })` folds
records as `reducer(accumulator, record, index)` and returns the final
accumulator. All require eager execution.
