# Planned typed actual-batch materialization

The ordinary `sample_typed_batch_graph_pass` delegates its unchanged actual-row
body to a private planned tail. It retains its request version, draw order,
calibration lifecycle and complete record bytes. An enclosing I2 scope can provide
its accepted typed plan and use an explicit materialized record that refuses
standalone replay. The optional frozen-function resolver is the same internal
contract used by independent typed I2 reconstruction; it does not change ordinary
sampling. Late-failure injection follows the extracted seam and still asserts
rollback of all four caller streams.

Complete sorted compact JSON hashes match baseline8ca41df for all seven ordinary
modes. Fixture: `test_i2_converted_geometry.controls(mode,parent=True).geometry`,
four RNG seeds8,2,5,6, ordinary `sample_typed_batch_graph_pass`.

| Mode | Before = after SHA256 |
| --- | --- |
| neighbor_id | 8cd1f479e3240795884f9646e18a37c06aca2a92cf302915d21daa8f42bf3e30 |
| neighbor_disc | 153bb1b3e2bbfce1b126f548b32e1c0af2225becfaa86509991a6d583d9c174c |
| neighbor_func | 95f6fb158bc44d6d45afb9c8c181db0656014b20b34218aeed14b161d84adedd |
| neighbor_int | bd5a0392deff7f7dace9efe900abda8c3eb9cf86f19fc6640ca256228433ddcc |
| softmax_id | e8ff14a1090dcfa95f09bacbe87f7373b7309b8c551383e8db40b155622d461e |
| softmax_disc | 85081fa3ee4b81d972673628b8a1c77c12a498ca30f5e1bdf31e3e9ca091bdf8 |
| softmax_int | 7df11039585e2c53250db05c8b480fee0b0df7aba2325f85adf6358c2e2323dd |
