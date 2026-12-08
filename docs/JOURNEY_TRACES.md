# Two traced delivery journeys (Step 5)

`usable_at_dispatch` = the information was available at or before the departure event T. Planned values (planned arrival, promise deadline) are known at plan / booking time even though the timestamps they refer to lie in the future.

## Ordinary journey (on time, one attempt, no incident)
| event_time | source_table | event | usable_at_dispatch |
|---|---|---|---|
| 2025-08-31 00:03:01 | consignments | Booking created | YES |
| 2025-08-31 00:18:01 | consignments | Recipient contact verified | YES |
| 2025-08-31 00:38:01 | scan_events | Scan: AT_DEPOT | YES |
| 2025-08-31 07:17:00 | dispatch_runs | Route plan created | YES |
| 2025-09-01 04:08:43 | forecast_updates | Forecast issued (traffic 0.67, rain 25.8 mm) | YES |
| 2025-09-01 07:07:01 | scan_events | Scan: SORTED | YES |
| 2025-09-01 07:15:00 | dispatch_runs | Loading started | YES |
| 2025-09-01 08:17:00 | dispatch_runs | Planned departure | YES |
| 2025-09-01 08:35:00 | dispatch_stops | Planned arrival at stop (plan value) | YES |
| 2025-09-01 09:08:41 | scan_events | Scan: LOADED | YES |
| 2025-09-01 09:21:00 | scan_events | Scan: OUT_FOR_DELIVERY | YES |
| 2025-09-01 09:21:00 | dispatch_runs | >>> VEHICLE DEPARTS = PREDICTION MOMENT T <<< | YES |
| 2025-09-01 09:40:25 | delivery_outcomes | Delivered | no (future) |
| 2025-09-01 09:40:25 | scan_events | Scan: DELIVERED_SCAN | no (future) |
| 2025-09-01 09:40:25 | delivery_attempts | Attempt 1: DELIVERED  | no (future) |
| 2025-09-01 09:44:45 | consignments | PROMISE DEADLINE (value known at booking) | YES |
| 2025-09-01 16:28:23 | delivery_outcomes | Case closed - outcome recorded | no (future) |

## Complicated journey (failed attempt, route incident, promise missed)
| event_time | source_table | event | usable_at_dispatch |
|---|---|---|---|
| 2025-09-01 03:15:36 | consignments | Booking created | YES |
| 2025-09-01 03:30:36 | consignments | Recipient contact verified | YES |
| 2025-09-01 04:18:39 | scan_events | Scan: AT_DEPOT | YES |
| 2025-09-01 05:01:00 | dispatch_runs | Route plan created | YES |
| 2025-09-02 05:20:55 | forecast_updates | Forecast issued (traffic 0.71, rain 15.0 mm) | YES |
| 2025-09-02 07:09:24 | scan_events | Scan: SORTED | YES |
| 2025-09-02 07:22:00 | dispatch_runs | Loading started | YES |
| 2025-09-02 08:01:00 | dispatch_runs | Planned departure | YES |
| 2025-09-02 08:13:13 | scan_events | Scan: LOADED | YES |
| 2025-09-02 08:17:00 | scan_events | Scan: OUT_FOR_DELIVERY | YES |
| 2025-09-02 08:17:00 | dispatch_runs | >>> VEHICLE DEPARTS = PREDICTION MOMENT T <<< | YES |
| 2025-09-02 08:34:00 | forecast_updates | Forecast issued (traffic 0.73, rain 16.0 mm) | no (future) |
| 2025-09-02 09:29:04 | dispatch_stops | Planned arrival at stop (plan value) | YES |
| 2025-09-02 09:39:52 | route_incidents | Incident: Unexpected congestion (63 min) | no (future) |
| 2025-09-02 10:38:50 | delivery_attempts | Attempt 1: FAILED (Unable to contact) | no (future) |
| 2025-09-02 11:27:22 | consignments | PROMISE DEADLINE (value known at booking) | YES |
| 2025-09-03 05:55:21 | delivery_outcomes | Delivered | no (future) |
| 2025-09-03 05:55:21 | scan_events | Scan: DELIVERED_SCAN | no (future) |
| 2025-09-03 05:55:21 | delivery_attempts | Attempt 2: DELIVERED  | no (future) |
| 2025-09-03 08:18:05 | delivery_outcomes | Case closed - outcome recorded | no (future) |

**Lesson:** in both journeys everything *after* the `VEHICLE DEPARTS` row — later scans, attempts, incidents, delivery and the outcome — is future information. The only post-departure thing we are allowed to use later is the **resolved outcome as history for other routes**, once `case_closed_at` has passed.
