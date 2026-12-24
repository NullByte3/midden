# midden

Find what is holding a JVM heap dump's memory: retained sizes, owners, leak suspects. One static
binary, no JDK needed.

It reads `.hprof` dumps from `jcmd`, `jmap` or `-XX:+HeapDumpOnOutOfMemoryError`, gzipped or inside a
tar or zip, and builds the full object graph and dominator tree, so every object has a retained size.

## Install

Every version is on the [releases page](https://github.com/NullByte3/midden/releases) with its
changes and binaries for Linux (static, any distro), Windows and macOS ARM64 (M-series).

```sh
curl -fsSLO https://github.com/NullByte3/midden/releases/latest/download/midden-x86_64-unknown-linux-musl
sudo install midden-x86_64-unknown-linux-musl /usr/local/bin/midden
```

```sh
curl -fsSLO https://github.com/NullByte3/midden/releases/latest/download/midden-aarch64-apple-darwin
sudo install -d /usr/local/bin
sudo install midden-aarch64-apple-darwin /usr/local/bin/midden
```

```powershell
Invoke-WebRequest https://github.com/NullByte3/midden/releases/latest/download/midden-x86_64-pc-windows-gnu.exe -OutFile midden.exe
```

Or `cargo install --path .`.

## Usage

```sh
midden server.hprof                          # full report
midden server.hprof --class ObjectMapper     # one class: referrers, owners, root paths
midden server.hprof --object 0x7f3a1234      # one object: fields, owners, what it retains
midden server.hprof --find jdbc:postgresql   # strings containing the text, and who holds them
midden server.hprof --where 'StandardSession.isValid=false'
midden after.hprof --baseline before.hprof   # what grew between two dumps
midden server.hprof --only suspects --json   # for scripts
midden server.hprof --shell                  # drill in without re-reading the file
```

```
  leak suspects  objects or classes retaining ≥10% of the live heap
    1.  983.7MB  64.1%  class Big @0x740920000
          979.5MB  63.8%  static Big.MAP java.util.HashMap @0x740920090
          979.5MB  63.8%  .table java.util.HashMap$Node[8,388,608] @0x77ba00000  ← accumulation point
       keeps  27,999,745 objects: 4,000,000 × int[] 183.1MB | 4,000,000 × HashMap$Node 183.1MB | ...
```

Sections: heap, suspects, biggest, classes, collections, threads, locals, loaders, strings, arrays,
boxed, references, garbage, system, direct and baseline. Pick them with `--only` and `--skip`.
`midden --help` lists every flag.

- Soft, weak and phantom referents do not count as held unless `--include-soft` or `--include-weak`.
- Sizes follow MAT by default. `--sizes compressed` gives HotSpot's compressed-oops footprint.
- The first run caches the index in `<dump>.midden/`, so later runs start at the report. Turn it off
  with `--no-cache`.
- Expect 10 to 15 bytes of RAM per object, plus a few megabytes per thread, and up to 50 when nearly every
  object is referenced from all over the heap. The dump itself is streamed.

## Benchmark

midden compared with Eclipse MAT 1.17, both on the same 8 CPUs of a Ryzen 9 7945HX. Each dump was in the page
cache before its runs, and the tables show the best of 2 or 3 runs. MAT had a heap of 3 GB, and of 12 GB for
the 5.6 GB dump. That one comes from a real server, the others are generated: `mixed` has maps, lists,
strings and buffers like a server, `arrays` only primitive arrays, `chain` is one linked list, and in `random`
every object references three others anywhere in the heap.

### Cold first run

Time from start to a finished result, with no index or cache on disk. MAT is parse plus Leak Suspects.

| Dump | Objects | midden | midden, 1 thread | MAT |
|---|---:|---:|---:|---:|
| Java server, 5.6 GB | 71 M | **2.50 seconds** | 13.46 seconds | 97.51 seconds |
| mixed, 698 MB | 11.9 M | **0.52 seconds** | 2.07 seconds | 16.39 seconds |
| mixed, 217 MB | 3.7 M | **0.19 seconds** | 0.59 seconds | 6.45 seconds |
| arrays, 1.0 GB | 83 k | **0.10 seconds** | 0.21 seconds | 1.87 seconds |
| chain, 430 MB | 8.0 M | **0.65 seconds** | 1.17 seconds | 11.29 seconds |
| random, 947 MB | 19.2 M | **6.02 seconds** | 34.20 seconds | 71.94 seconds |

midden was 12 to 39 times faster than MAT, and faster on a single thread than MAT on eight.

### Reopening an indexed dump

| Dump | midden | MAT |
|---|---:|---:|
| Java server, 5.6 GB | **1.86 seconds** | 14.11 seconds |
| mixed, 698 MB | **0.48 seconds** | 4.56 seconds |
| mixed, 217 MB | **0.15 seconds** | 2.46 seconds |
| arrays, 1.0 GB | **0.06 seconds** | 1.41 seconds |
| chain, 430 MB | **0.61 seconds** | 4.52 seconds |
| random, 947 MB | **5.55 seconds** | 11.74 seconds |

midden's cache only stores the parse, so it saves the reading and not the analysis.

### Memory

Peak RSS of a cold first run. MAT's follows from the heap it is given.

| Dump | midden | MAT |
|---|---:|---:|
| Java server, 5.6 GB | **0.6 GB** | 12.7 GB |
| mixed, 698 MB | **0.2 GB** | 2.1 GB |
| random, 947 MB | **0.9 GB** | 3.4 GB |


### Features

The other tools are MAT 1.17, JProfiler 16.2.1 and VisualVM 2.2.2.

| | midden | MAT | JProfiler | VisualVM |
|---|---|---|---|---|
| Retained sizes and dominator tree | yes | yes | yes | yes |
| Leak suspects report | yes, objects and classes, with the accumulation point | yes | no, biggest objects view | no |
| Path from a GC root, with field names | yes, printed for every suspect | yes | yes, in the GUI | yes, in the GUI |
| Thread, frame and line that roots an object | yes | yes | in the GUI | in the GUI |
| Class histogram, shallow and retained | yes, also by package | yes | yes | yes |
| Collection fill ratios and empty collections | yes | yes | yes, inspections | through OQL |
| Duplicate strings and arrays | yes | yes | yes, inspections | through OQL |
| Thread locals, class loaders | yes | yes | class loaders | not checked |
| Soft, weak and phantom references | excluded by default, `--include-soft` and `--include-weak` | followed | excluded, options to keep | followed |
| Unreachable objects | reported separately | dropped, option to keep | dropped, option to keep | not checked |
| Direct buffers | yes | through OQL | not checked | through OQL |
| Compare two dumps | `--baseline` | histogram compare in the GUI | `jpcompare` and the GUI | yes, in the GUI |
| Query objects | `--class`, `--object`, `--find`, `--where`, `--shell` | OQL | heap walker filters | OQL |
| Reads gzip, tar and zip | yes | gzip | no | not checked |
| Headless report | yes, text or `--json` | yes, HTML zips | no, index only, results over MCP | no |
| Index cache | yes | yes | yes | yes |
| Needs a JVM | no, one static binary | yes | yes | yes |
| License | MIT | EPL 2.0 | commercial | GPL 2 with Classpath Exception |

## Development

CI runs `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`.
## License

MIT, see [LICENSE](LICENSE).
