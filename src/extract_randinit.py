import extract_real as E

_orig_load = E.load_cfg


def _load_cfg_rand(path):
    c = _orig_load(path)
    c["out_dir"] = "activations_rand"
    return c


def _build_model_rand(spec, device, dtype):
    backend, hf_id = spec["backend"], spec["id"]
    if backend == "timm":
        import timm
        m = timm.create_model(hf_id, pretrained=False, num_classes=0).eval().to(device, dtype)
        depth = len(m.blocks)
        cfg = timm.data.resolve_data_config({}, model=m)
        tfm = timm.data.create_transform(**cfg)
        return backend, m, depth, (lambda pil: tfm(pil.convert("RGB")))
    else:
        from transformers import AutoModel, AutoConfig, AutoImageProcessor
        conf = AutoConfig.from_pretrained(hf_id)
        m = AutoModel.from_config(conf).eval().to(device, dtype)
        depth = m.config.num_hidden_layers
        proc = AutoImageProcessor.from_pretrained(hf_id)
        def pp(pil):
            return proc(images=pil.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        return backend, m, depth, pp


E.load_cfg = _load_cfg_rand
E.build_model = _build_model_rand

if __name__ == "__main__":
    E.main()
