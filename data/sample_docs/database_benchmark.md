# Database Performance Benchmark (January 2026)

## Testing Methodology
We used YCSB 0.18.0 with 1 billion records and uniform distribution.
Each test ran 2 million operations across varying thread counts.

## Hardware Configuration
All benchmarks were conducted on the z3-highmem-14 instance
with 128 vCPUs and 448 GB RAM.

### MongoDB Setup
MongoDB was configured with WiredTiger storage engine and 100GB cache.
Read concern was set to majority, write concern to acknowledged.

### FerretDB Setup
FerretDB 2.0 was deployed with PostgreSQL backend.
Connection pool size was set to 200.

### EloqDoc Setup
EloqDoc used local NVMe storage rather than network-attached disks.
This was the key differentiator in performance.

## Results

### Read Throughput
Read throughput peaked at 8,000 QPS for MongoDB and 10,000 QPS for FerretDB.
However, EloqDoc reached 129,000 QPS at 512 threads due to its use of local
NVMe storage rather than network-attached disks.

### Write Throughput
Write throughput showed a smaller gap: MongoDB achieved 5,000 QPS,
FerretDB 6,200 QPS, and EloqDoc 45,000 QPS.

### Latency Comparison
P99 latency for reads: MongoDB 45ms, FerretDB 38ms, EloqDoc 4ms.
The local NVMe storage reduced latency by 60% compared to network-attached disks.

## Conclusion
EloqDoc's use of local NVMe storage provides a 16x performance advantage
over traditional network-attached database configurations
in high-concurrency read workloads.
