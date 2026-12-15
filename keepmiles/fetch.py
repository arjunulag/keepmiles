"""Download a slice of the public NGSIM I-80 vehicle trajectory data.

Source: US DOT open data, "Next Generation Simulation (NGSIM) Vehicle
Trajectories and Supporting Data", dataset 8ect-6jqj on
data.transportation.gov. Public domain, no account needed.

The I-80 extract on this portal holds two recording windows: about 18 minutes
starting at 1113433135300, and about 3 more minutes 90 minutes later. I pull
both of them whole, in 25-second slices, which is about 1 million rows and
roughly 200 MB of JSON. Slices are fetched by time range rather than by offset,
because Socrata's offset paging on this table is very slow, and 25 seconds
keeps every slice under the 50,000-row response cap.
"""
import json
import os
import time
import urllib.parse
import urllib.request

RESOURCE = "https://data.transportation.gov/resource/8ect-6jqj.json"
FIELDS = [
    "vehicle_id", "global_time", "local_y", "v_vel", "v_acc",
    "v_class", "v_length", "lane_id", "space_headway", "time_headway",
    "preceding",
]
# (start of the recording window as a millisecond epoch, seconds to pull).
# Both found by probing the table; there is no third window.
WINDOWS = [(1113433135300, 1100), (1113438535300, 250)]
SLICE_MS = 25_000
PAGE_LIMIT = 50000


def fetch_slice(location, t0, t1):
    params = {
        "$select": ",".join(FIELDS),
        "$where": "location='%s' AND global_time >= %d AND global_time < %d"
                  % (location, t0, t1),
        "$limit": PAGE_LIMIT,
    }
    url = RESOURCE + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=300) as r:
        return json.load(r)


def main(location="i-80", outdir="data/raw"):
    os.makedirs(outdir, exist_ok=True)
    for w, (start, seconds) in enumerate(WINDOWS):
        for i in range(-(-seconds * 1000 // SLICE_MS)):
            t0 = start + i * SLICE_MS
            path = os.path.join(outdir, "%s_w%d_%02d.json" % (location, w, i))
            if os.path.exists(path):
                print("have", path, flush=True)
                continue
            for attempt in range(4):
                try:
                    rows = fetch_slice(location, t0, t0 + SLICE_MS)
                    break
                except Exception as exc:          # network flake
                    print("retry", w, i, attempt, exc, flush=True)
                    time.sleep(10)
            else:
                raise SystemExit("gave up on window %d slice %d" % (w, i))
            if len(rows) >= PAGE_LIMIT:
                print("WARNING: slice hit the %d row cap" % PAGE_LIMIT, path, flush=True)
            with open(path, "w") as fh:
                json.dump(rows, fh)
            print("wrote", path, len(rows), "rows", flush=True)


if __name__ == "__main__":
    main()
