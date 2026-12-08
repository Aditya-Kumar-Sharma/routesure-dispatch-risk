# ER diagram — RouteSure (14 tables)

![ER diagram](ER_DIAGRAM.png)

*(vector version: `ER_DIAGRAM.svg`)*

**Colour legend (when can the table be used for a prediction made at vehicle departure, T?)**

| Colour | Meaning | Tables |
|---|---|---|
| Blue | Known at dispatch (plan / booking / parcel facts) | `dispatch_runs`, `dispatch_stops`, `consignments`, `parcels` |
| Grey | Master data (static) | `depots`, `zones`, `drivers`, `vehicles` |
| Amber | **Mixed — filter by event timestamp** | `forecast_updates` (revisions after T), `scan_events` (scans after T + duplicates), `maintenance_events` (jobs completed after T) |
| Red | **Future information — never a feature** (only usable later as *history* once resolved) | `delivery_attempts`, `delivery_outcomes`, `route_incidents` |

## Cardinalities and the grain
- `depots 1—* zones / drivers / vehicles / dispatch_runs`; `drivers 1—* dispatch_runs`; `vehicles 1—* dispatch_runs, maintenance_events`
- `dispatch_runs 1—* consignments` (≈ 11 per route); `dispatch_runs 1—* forecast_updates, route_incidents`
- `consignments 1—1 dispatch_stops`; `consignments 1—1 delivery_outcomes`; `consignments 1—* parcels`, `delivery_attempts`
- `parcels 1—* scan_events`; `zones 1—* consignments (recipient_zone_id)`

**Prediction grain = `consignments` (46,628 rows): one commitment = one stop = one promise deadline.** Everything below it (parcels 66k, scans 333k, attempts 48k) is aggregated *up* to it before joining; everything above it (routes, drivers, vehicles, depots) is joined *down* many-to-one.

Joining raw tables blindly (consignments × parcels × scans × attempts) creates **343,735 rows** from 46,628 real commitments (7.4×).

## Same relationships as Mermaid (renders on GitHub)
```mermaid
erDiagram
    DEPOTS ||--o{ ZONES : has
    DEPOTS ||--o{ DRIVERS : home
    DEPOTS ||--o{ VEHICLES : home
    DEPOTS ||--o{ DISPATCH_RUNS : starts
    DRIVERS ||--o{ DISPATCH_RUNS : drives
    VEHICLES ||--o{ DISPATCH_RUNS : used_in
    VEHICLES ||--o{ MAINTENANCE_EVENTS : serviced
    DISPATCH_RUNS ||--o{ CONSIGNMENTS : carries
    DISPATCH_RUNS ||--o{ DISPATCH_STOPS : plans
    DISPATCH_RUNS ||--o{ FORECAST_UPDATES : weather
    DISPATCH_RUNS ||--o{ ROUTE_INCIDENTS : incidents
    ZONES ||--o{ CONSIGNMENTS : recipient_zone
    CONSIGNMENTS ||--|| DISPATCH_STOPS : stop
    CONSIGNMENTS ||--|| DELIVERY_OUTCOMES : outcome
    CONSIGNMENTS ||--o{ PARCELS : contains
    CONSIGNMENTS ||--o{ DELIVERY_ATTEMPTS : attempts
    PARCELS ||--o{ SCAN_EVENTS : scanned
```

## Timeline picture
![timeline](PREDICTION_TIMELINE.png)
