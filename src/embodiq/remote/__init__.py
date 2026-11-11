"""Remote policies: evaluate a model that runs in its own process, environment or machine.

EmbodiQ keeps the simulator, the protocol, the statistics and the report; the model
side only has to answer "observation in, action chunk out" over a websocket. The wire
format is that of openpi's policy server (msgpack with numpy arrays, server metadata as
the first message), so an openpi ``serve_policy.py`` works unchanged and any other model
needs a few lines (``embodiq.remote.server``).
"""
