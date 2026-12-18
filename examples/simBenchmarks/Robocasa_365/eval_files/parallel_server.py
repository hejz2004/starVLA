"""RoboCasa parallel evaluation server; existing native12 normalization contract."""
import logging
from deployment.model_server.server_policy import build_argparser
from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.seed_utils import set_seed_everywhere
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer

def main():
    args = build_argparser().parse_args()
    set_seed_everywhere(args.seed if args.seed is not None else 7)
    wrapper = PolicyServerWrapper(args.ckpt_path, device="cuda", use_bf16=args.use_bf16)
    from starVLA.model.framework.VLM4A.QwenPI import Qwen_PI
    if not isinstance(wrapper._framework, Qwen_PI):
        raise ValueError("This seeded server requires QwenPI or its DualStream subclass")
    # CPU checkpoint-loading buffers are no longer needed after transfer to PPU.
    import gc, ctypes
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)
    metadata = dict(wrapper.metadata, inference_rng="per-example-seed-v1", seed=args.seed)
    WebsocketPolicyServer(wrapper, host="127.0.0.1", port=args.port,
                          idle_timeout=args.idle_timeout, metadata=metadata).serve_forever()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
