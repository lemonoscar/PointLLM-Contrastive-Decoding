import argparse
from transformers import AutoTokenizer
import torch
import os
from pointllm.conversation import conv_templates, SeparatorStyle
from pointllm.utils import disable_torch_init
from pointllm.model import *
from pointllm.model.utils import KeywordsStoppingCriteria
from pointllm.model.contrastive_decoding import contrastive_point_decoding

from pointllm.data import load_objaverse_point_cloud
from pointllm.data.utils import make_fuzzy_point_cloud

try:
    from transformers import BitsAndBytesConfig
except Exception:
    BitsAndBytesConfig = None

import os


def resolve_model_device(model: torch.nn.Module) -> torch.device:
    """Return the primary device for a (possibly dispatched) model."""
    devices = [p.device for p in model.parameters() if p.device.type != "meta"]
    if not devices:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for dev in devices:
        if dev.type == "cuda":
            return dev
    return devices[0]

def load_point_cloud(args):
    object_id = args.object_id
    print(f"[INFO] Loading point clouds using object_id: {object_id}")
    point_cloud = load_objaverse_point_cloud(args.data_path, object_id, pointnum=8192, use_color=True)
    
    return object_id, torch.from_numpy(point_cloud).unsqueeze_(0).to(torch.float32)


def load_point_clouds_with_fuzzy(args):
    """Load full point cloud and build a fuzzy variant for contrastive decoding."""
    object_id = args.object_id
    print(f"[INFO] Loading point clouds using object_id: {object_id}")
    base_point_cloud = load_objaverse_point_cloud(args.data_path, object_id, pointnum=8192, use_color=True)
    fuzzy_point_cloud = make_fuzzy_point_cloud(
        base_point_cloud,
        keep_ratio=args.fuzzy_keep_ratio,
        noise_std=args.fuzzy_noise_std,
        renormalize=True,
    )
    full_tensor = torch.from_numpy(base_point_cloud).unsqueeze_(0).to(torch.float32)
    fuzzy_tensor = torch.from_numpy(fuzzy_point_cloud).unsqueeze_(0).to(torch.float32)
    return object_id, full_tensor, fuzzy_tensor

def init_model(args):
    # Model
    disable_torch_init()

    model_path = args.model_path 
    print(f'[INFO] Model name: {model_path}')

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    quant_config = None
    model_kwargs = dict(low_cpu_mem_usage=True, use_cache=True)
    if args.load_in_4bit or args.load_in_8bit:
        if BitsAndBytesConfig is None:
            raise ImportError("BitsAndBytesConfig not available. Please update transformers or install bitsandbytes.")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=args.load_in_4bit,
            load_in_8bit=args.load_in_8bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=args.bnb_compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        print(f"[INFO] Loading with quantization: 4bit={args.load_in_4bit}, 8bit={args.load_in_8bit}, compute_dtype={args.bnb_compute_dtype}")
        model_kwargs.update({
            "quantization_config": quant_config,
            "device_map": "auto",
        })
    else:
        model_kwargs["torch_dtype"] = args.torch_dtype

    try:
        model = PointLLMLlamaForCausalLM.from_pretrained(model_path, **model_kwargs)
    except ValueError as e:
        if quant_config is not None and "4-bit" in str(e):
            print("[Warning] Quantized load failed with device_map; retrying without device_map dispatch.")
            model_kwargs.pop("device_map", None)
            model = PointLLMLlamaForCausalLM.from_pretrained(model_path, **model_kwargs)
        else:
            raise

    if quant_config is None:
        model = model.cuda()
        model_device = torch.device("cuda")
    else:
        model_device = resolve_model_device(model)

    # Keep point backbone/projector in (half) precision on the model device
    mm = model.get_model()
    mm.point_backbone = mm.point_backbone.to(dtype=args.point_dtype, device=model_device)
    mm.point_proj = mm.point_proj.to(dtype=args.point_dtype, device=model_device)
    model.initialize_tokenizer_point_backbone_config_wo_embedding(tokenizer)

    args.model_device = model_device
    model.eval()

    mm_use_point_start_end = getattr(model.config, "mm_use_point_start_end", False)
    # Add special tokens ind to model.point_config
    point_backbone_config = model.get_model().point_backbone_config
    
    if mm_use_point_start_end:
        if "v1" in model_path.lower():
            conv_mode = "vicuna_v1_1"
        else:
            raise NotImplementedError

        conv = conv_templates[conv_mode].copy()

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    keywords = [stop_str]
    
    return model, tokenizer, point_backbone_config, keywords, mm_use_point_start_end, conv

def start_conversation(args, model, tokenizer, point_backbone_config, keywords, mm_use_point_start_end, conv):
    model_device = getattr(args, "model_device", resolve_model_device(model))
    point_token_len = point_backbone_config['point_token_len']
    default_point_patch_token = point_backbone_config['default_point_patch_token']
    default_point_start_token = point_backbone_config['default_point_start_token']
    default_point_end_token = point_backbone_config['default_point_end_token']
    # The while loop will keep running until the user decides to quit
    print("[INFO] Starting conversation... Enter 'q' to exit the program and enter 'exit' to exit the current conversation.")
    while True:
        print("-" * 80)
        # Prompt for object_id
        object_id = input("[INFO] Please enter the object_id or 'q' to quit: ")
        
        # Check if the user wants to quit
        if object_id.lower() == 'q':
            print("[INFO] Quitting...")
            break
        else:
            # print info
            print(f"[INFO] Chatting with object_id: {object_id}.")
        
        # Update args with new object_id
        args.object_id = object_id.strip()
        
        # Load the point cloud data
        try:
            if args.use_contrastive_point:
                id, point_clouds, fuzzy_point_clouds = load_point_clouds_with_fuzzy(args)
            else:
                id, point_clouds = load_point_cloud(args)
                fuzzy_point_clouds = None
        except Exception as e:
            print(f"[ERROR] {e}")
            continue
        point_clouds = point_clouds.to(device=model_device, dtype=args.point_dtype)
        fuzzy_point_clouds = (
            None if fuzzy_point_clouds is None else fuzzy_point_clouds.to(device=model_device, dtype=args.point_dtype)
        )

        # Reset the conversation template
        conv.reset()

        print("-" * 80)

        # Start a loop for multiple rounds of dialogue
        for i in range(100):
            # This if-else block ensures the initial question from the user is included in the conversation
            qs = input(conv.roles[0] + ': ')
            if qs == 'exit':
                break
            
            if i == 0:
                if mm_use_point_start_end:
                    qs = default_point_start_token + default_point_patch_token * point_token_len + default_point_end_token + '\n' + qs
                else:
                    qs = default_point_patch_token * point_token_len + '\n' + qs

            # Append the new message to the conversation history
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            inputs = tokenizer([prompt])

            input_ids = torch.as_tensor(inputs.input_ids, device=model_device)
            attention_mask = torch.as_tensor(inputs.attention_mask, device=model_device)

            stopping_criteria = KeywordsStoppingCriteria(keywords, tokenizer, input_ids)
            stop_str = keywords[0]

            with torch.inference_mode():
                if args.use_contrastive_point:
                    output_ids = contrastive_point_decoding(
                        model=model,
                        tokenizer=tokenizer,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        full_point_clouds=point_clouds,
                        fuzzy_point_clouds=fuzzy_point_clouds,
                        max_new_tokens=args.max_new_tokens,
                        contrastive_top_k=args.contrastive_top_k,
                        alpha=args.contrastive_alpha,
                        temperature_anchor=args.anchor_temperature,
                        temperature_fuzzy=args.fuzzy_temperature,
                        stopping_criteria=[stopping_criteria],
                        eos_token_id=tokenizer.eos_token_id,
                    )
                else:
                    output_ids = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        point_clouds=point_clouds,
                        do_sample=True,
                        temperature=1.0,
                        top_k=50,
                        max_new_tokens=args.max_new_tokens,
                        top_p=0.95,
                        stopping_criteria=[stopping_criteria])

            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
            outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            outputs = outputs.strip()

            # Append the model's response to the conversation history
            conv.pop_last_none_message()
            conv.append_message(conv.roles[1], outputs)
            print(f'{conv.roles[1]}: {outputs}\n')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, \
       default="RunsenXu/PointLLM_7B_v1.2")

    parser.add_argument("--data_path", type=str, default="data/objaverse_data")
    parser.add_argument("--torch_dtype", type=str, default="float16", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--point_dtype", type=str, default="float16", choices=["float16", "bfloat16"], help="Precision for point backbone/projector.")
    parser.add_argument("--load_in_4bit", action="store_true", help="Quantize LLM to 4bit (requires bitsandbytes).")
    parser.add_argument("--load_in_8bit", action="store_true", help="Quantize LLM to 8bit (requires bitsandbytes).")
    parser.add_argument("--bnb_compute_dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"], help="Compute dtype for 4bit quantization.")
    parser.add_argument("--use_contrastive_point", action="store_true", help="Enable contrastive decoding with fuzzy/full point clouds.")
    parser.add_argument("--contrastive_top_k", type=int, default=6, help="Top-k candidates from fuzzy branch.")
    parser.add_argument("--contrastive_alpha", type=float, default=0.6, help="Anchor weight in contrastive scoring.")
    parser.add_argument("--anchor_temperature", type=float, default=0.2, help="Temperature for anchor (full point cloud) branch.")
    parser.add_argument("--fuzzy_temperature", type=float, default=0.8, help="Temperature for fuzzy point cloud branch.")
    parser.add_argument("--fuzzy_keep_ratio", type=float, default=0.5, help="Fraction of points kept for fuzzy view.")
    parser.add_argument("--fuzzy_noise_std", type=float, default=0.005, help="Noise std added to fuzzy view (in normalized space).")
    parser.add_argument("--max_new_tokens", type=int, default=512, help="Max new tokens to generate.")

    args = parser.parse_args()

    dtype_mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }

    args.torch_dtype = dtype_mapping[args.torch_dtype]
    args.point_dtype = dtype_mapping[args.point_dtype]
    args.bnb_compute_dtype = dtype_mapping[args.bnb_compute_dtype]
    args.model_path = args.model_name

    model, tokenizer, point_backbone_config, keywords, mm_use_point_start_end, conv = init_model(args)
    
    start_conversation(args, model, tokenizer, point_backbone_config, keywords, mm_use_point_start_end, conv)
