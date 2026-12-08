# RouteSure source relationships (join guide, not a model design)

The tables are **at different levels of detail**. You must infer the final prediction unit from the business problem. These paths describe valid foreign-key references; they do not instruct you to join everything into one row.

- `dispatch_runs.route_id` ↔ `dispatch_stops.route_id`, `consignments.route_id`, `forecast_updates.route_id`, `route_incidents.route_id`
- `dispatch_runs.depot_id` → `depots.depot_id`
- `dispatch_runs.driver_id` → `drivers.driver_id`
- `dispatch_runs.vehicle_id` → `vehicles.vehicle_id`; `maintenance_events.vehicle_id` → `vehicles.vehicle_id`
- `dispatch_stops.consignment_id` ↔ `consignments.consignment_id`; `consignments.recipient_zone_id` → `zones.zone_id`
- `parcels.consignment_id` → `consignments.consignment_id`
- `scan_events.parcel_id` → `parcels.parcel_id`
- `delivery_attempts.consignment_id` → `consignments.consignment_id`
- `delivery_outcomes.consignment_id` → `consignments.consignment_id`
- `zones.depot_id` → `depots.depot_id`

A one-to-many join can **multiply rows**. Preview key uniqueness and counts before every merge, and aggregate child tables to the appropriate chosen output unit.

**Timing:** `forecast_updates` can have multiple revisions; `scan_events` includes timestamps before and after dispatch plus ingestion duplicates. `route_incidents`, `delivery_attempts` and `delivery_outcomes` are records of later operational events, not features that the dispatch supervisor already knew.
