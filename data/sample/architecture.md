# Platform architecture

The platform separates search traffic, index builds, and analytics storage.

## Query Gateway

The Query Gateway authenticates requests and routes them to search shards. The Search team owns the Query Gateway. Its failure mode is HTTP 503 when the routing table is stale.

## Indexer

The Indexer builds hybrid indexes and publishes the routing table every 15 minutes. The Search team owns the Indexer.

## Warehouse

The Warehouse stores analytical tables. The Data platform team owns the Warehouse. Harbor BI queries the Warehouse over the internal SQL gateway.
