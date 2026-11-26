# March 2024 outage

On 12 March 2024 Aurora Search returned HTTP 503 for 42 minutes. The failed component was the Query Gateway. The gateway failed because the Indexer published a stale routing table at 09:10 UTC. Harbor BI was unaffected because it does not use the Query Gateway.
