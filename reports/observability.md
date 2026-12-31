# Incident report: rejected and slow predictions

Two problems were caused on purpose on the forecast API, then diagnosed from the Grafana dashboard and
the request logs. The API runs in the local kind cluster (`k8s/`). The traffic is synthetic and comes
from `k8s/traffic.py`.

![Dashboard during the exercise](observability-dashboard.png)

31 December 2026. Chart times are Paris time; log times are UTC, one hour earlier.

| Phase | Start | Requests | 422 | 5xx | p50 | p95 |
|---|---|---:|---:|---:|---:|---:|
| Baseline | 01:58:35 | 130 | 0% | 0% | 158 ms | 213 ms |
| Mixed | 01:59:40 | 130 | 26% | 0% | 146 ms | 197 ms |
| Baseline (recovery) | 02:00:45 | 130 | 0% | 0% | 140 ms | 199 ms |
| Slow | 02:01:49 | 629 | 0% | 0% | 1,207 ms | 1,954 ms |
| Baseline (recovery) | 02:02:55 | 130 | 0% | 0% | 135 ms | 194 ms |

The percentages and percentiles are chart values from the later part of each phase, over a 30-second
window. The first seconds of the charts still show requests from an earlier trial run.

## Incident 1: rejected requests

**Signal.** From 01:59:45 the 422 line rose to about 26% and stayed there. The 5xx line stayed at 0%,
and p50 of the successful requests did not change. The script counted 32 rejected requests out of 130
(25%), which matches.

**Evidence.** Request `7d61bf1e63714f25a6077cc37a62696e`, in the pod's log:

```json
{"time": "2026-12-31T01:00:14.045+00:00", "request_id": "7d61bf1e63714f25a6077cc37a62696e", "method": "POST", "path": "/predict", "status": 422, "duration_ms": 1.7, "reason": "body.airborne: missing"}
```

**Diagnosis.** The request had no `airborne` field, which holds the five aircraft counts. The API refused
it in 1.7 ms, before the model was used. A 5xx would mean that the service itself had failed. The other
three requests in four were complete, so they still got 200. In a real incident, the next question would
be whether a client changed its request or a release changed the API.

**Recovery.** Valid traffic resumed at 02:00:45 at the same rate of 2 requests per second. The 422 line
was back to 0% by 02:01:15, once the 30-second window held only valid requests.

**Note.** p95 also rose to about 630 ms from 02:00:30 to 02:00:55. The logs show three successful requests
that took between 0.5 and 1.2 s. With so few requests in the window, two or three slow ones are enough to
move p95, while p50 did not change. Their cause is not known.

## Incident 2: slow successful requests

**Signal.** From 02:01:55, p50 rose from about 0.15 s to 1.2 s and p95 from about 0.2 s to between 1.6 and
2 s. Both error lines stayed at 0%: every one of the 629 requests got a 200. An error chart alone would
have missed this incident.

**Evidence.** Request `d7e6f36c287241d994bfdd1bc6ccbeda`, in the pod's log. A typical baseline request
takes about 150 ms:

```json
{"time": "2026-12-31T01:02:02.205+00:00", "request_id": "d7e6f36c287241d994bfdd1bc6ccbeda", "method": "POST", "path": "/predict", "status": 200, "duration_ms": 1192.0, "reason": null}
```

**Diagnosis.** The pod did not have enough CPU for the traffic. The request rate rose from 2 to about 10 per
second, from 12 clients at once. In a shorter repeat of the two phases, the pod reached its limit of 2 CPUs
in 150 of 155 scheduling periods during `slow`, against 1 of 136 during `baseline` (`nr_throttled` in the
container's `cpu.stat`). The model did not change. p50 and p95 both rose because the load slowed almost
every request, not only a few.

All the traffic went to one of the two pods, because `kubectl port-forward` connects to a single pod.
Through the Kubernetes Service it would have been shared between both.

**Recovery.** The load went back to 2 requests per second at 02:02:55. By 02:03:25, p50 was 142 ms and p95
194 ms, close to the starting values, with valid requests still answered.

## What these measurements cannot tell

**Are the forecasts accurate?** A fast 200 can carry a poor forecast. Answering that needs the number of
aircraft actually airborne 30 minutes later. The dashboard scores the model that way in separate panels:
an average error of 23.3 aircraft, against 25.0 when assuming no change. That score covers only 24
forecasts, all from 18 December, so it says little about today.

## Reproduce

With the cluster running (`k8s/smoke.sh`), follow "Practise an incident" in the [README](../README.md).
