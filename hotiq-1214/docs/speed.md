# Speed

The numbers are in [measurements.md](measurements.md). Summary:

- **S2 (Unbound):** prose 63.8 tok/s, code 125.3 tok/s, facts 47.8 tok/s; acceptance
  22.4% / 63.7% / 29.1%; round 32.9–33.5 ms.
- **S1 (stock):** prose 63.1, code 126.3, facts 47.8; acceptance 21.8% / 64.4% / 28.5%.
- **S0 (placeholder tally):** prose 65.3, code 132.5, facts 50.9; acceptance 20.9% /
  64.4% / 28.9%.
- **Fresh boots:** prose 63.9–64.3, code 126.1–127.1, facts 49.0–49.4.

Prose is drafter-bound: about 2.1 tokens a round at about 30 rounds a second (33 ms a
round). The round time moved from ~31 ms (S0) to ~33 ms (S1/S2): S0→S1 is round-time
(code acceptance is 64.4% on both), S1→S2 is acceptance.

Never measure speed while another job reads the disk: the disk-busy capture shows
52.8 tok/s prose and 43.2 ms rounds against 63.8 and 33.0 on a quiet disk.
