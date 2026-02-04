from importlib import metadata
from vllm.v1.attention.backend import AttentionBackend, AttentionImpl, AttentionMetadataBuilder, AttentionCGSupport, AttentionType 
from vllm.v1.attention.backends.utils import split_decodes_and_prefills  
from dataclasses import dataclass
import hpc

from typing import ClassVar
import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.config.cache import CacheDType

BLOCK_SIZE = 64

class HPCAttentionBackend(AttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8"
    ]  
    @staticmethod  
    def get_name() -> str:  
        return "CUSTOM"  
      
    @staticmethod  
    def get_impl_cls():  
        return HPCAttentionImpl  
      
    @staticmethod  
    def get_builder_cls():  
        return HPCAttentionMetadataBuilder  
      
    @staticmethod  
    def get_kv_cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):  
        return (num_blocks, 2, block_size, num_kv_heads, head_size)  

@dataclass  
class HPCAttentionMetadata:  
    """HPC attention metadata containing decode and prefill information."""  
    block_size: int = 0
    cache_seqlens: torch.Tensor = None
    max_query_len: int = 1
    seq_lens: torch.Tensor = None
    block_table: torch.Tensor = None
    num_decodes: int = 0
    num_prefills: int = 0
    num_decode_tokens: int = 0
    num_prefill_tokens: int = 0
    num_reqs: int = 0
    slot_mapping: torch.Tensor = None
    query_start_loc: torch.Tensor = None

class HPCAttentionImpl(AttentionImpl):  
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None
        ):  
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: HPCAttentionMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass for HPC attention."""
        if output is None:
            num_tokens = query.shape[0]
            output = torch.empty(num_tokens, self.num_heads * self.head_size, dtype=query.dtype, device=query.device)
        if attn_metadata is None:
            # Profiling run
            return output.fill_(0)
        
        print("***********HPC attention backend begin***********")
        
        block_size = attn_metadata.block_size
        print(f"block_size: {block_size}")
        num_decode_tokens = attn_metadata.num_decode_tokens  
        print(f"num_decode_tokens: {num_decode_tokens}")
        num_prefill_tokens = attn_metadata.num_prefill_tokens 
        print(f"num_prefill_tokens: {num_prefill_tokens}")
        # 将生成的 key 和 value 缓存到 kv_cache 中
        # 判断是否需要更新block_table，还是在分配的时候就已经更新了
        # assert hasattr(torch.ops._C_cache_ops, "reshape_and_cache_flash")
        print(f"shape of key: {key.shape}")
        print(f"shape of value: {value.shape}")
        key_3d = key.contiguous().view(-1, self.num_kv_heads, self.head_size)
        value_3d = value.contiguous().view(-1, self.num_kv_heads, self.head_size)
        # print(f"shape of kv_cache: {kv_cache.shape}")
        # print(f"kv_cache_dtype: {self.kv_cache_dtype}, type: {type(self.kv_cache_dtype)}
        # print(f"kv_cache: {kv_cache}")
        # print(f"slot mapping: {attn_metadata.slot_mapping}")
        # assert attn_metadata.slot_mapping.max() < kv_cache.shape[0] * kv_cache.shape[2]
        # print(f"kv_cache.stride(3): {kv_cache.stride(3)}")
        # print(f"kv_cache.shape[2] * self.head_size: {kv_cache.shape[2] * self.head_size}")
        # assert kv_cache.stride(3) == kv_cache.shape[2] * self.head_size
        print(f"k_scale: {layer._k_scale}")
        print(f"v_scale: {layer._v_scale}")
        print(f"key_3d: {key_3d}")
        print(f"shape of key_3d: {key_3d.shape}")
        print(f"value_3d: {value_3d}")
        print(f"shape of value_3d: {value_3d.shape}")
        print("***********HPC attention store KV begin***********")
        torch.ops._C_cache_ops.reshape_and_cache_flash(
                key_3d,
                value_3d,
                kv_cache[:,0],
                kv_cache[:,1],
                attn_metadata.slot_mapping,
                "auto",
                layer._k_scale,
                layer._v_scale,
            )
        print("***********HPC attention store KV end***********")
        print(f"kv cache: {kv_cache}")
        if num_decode_tokens > 0:  
            decode_query = query[:num_decode_tokens].view(-1, self.num_heads, self.head_size)
            decode_key = kv_cache[:, 0].view(-1, block_size, self.num_kv_heads, self.head_size)
            decode_value = kv_cache[:, 1].view(-1, block_size, self.num_kv_heads, self.head_size)
            # Extract decode metadata  
            decode_block_ids = attn_metadata.block_table[:attn_metadata.num_reqs]  
            decode_num_seq_kvcache = attn_metadata.seq_lens[:attn_metadata.num_reqs]  
              
            # Call HPC decode attention  
            output_decode = hpc.attention_decode_bf16(  
                q=decode_query,  
                kcache=decode_key,  
                vcache=decode_value,  
                block_ids=decode_block_ids,  
                num_seq_kvcache=decode_num_seq_kvcache,  
                new_kv_included=True,
                splitk=True
            ) 
            output[:num_decode_tokens] = output_decode.view(-1, self.num_heads * self.head_size)
          
        if num_prefill_tokens > 0:  
            prefill_query = query[num_decode_tokens:].view(-1, self.num_heads, self.head_size)
            prefill_key = kv_cache[:, 0].view(-1, block_size, self.num_kv_heads, self.head_size)
            prefill_value = kv_cache[:, 1].view(-1, block_size, self.num_kv_heads, self.head_size)

            # Extract decode metadata  
            prefill_block_ids = attn_metadata.block_table[attn_metadata.num_reqs:]  
            prefill_num_seq_kvcache = attn_metadata.seq_lens[attn_metadata.num_reqs:]  
            # Args:
            # q: Query tensor for attention computation
            #     Shape: [total_seq, num_head_q, num_dim_qk]
            #     Dtype: bfloat16
            # kcache: Key tensor for attention computation in paged format.
            #         Constrainst the unused slots in last block of vcache for each request to be set zeros.
            #     Shape: [num_blocks, block_size, num_head_kv, num_dim_qk]
            #     Dtype: bfloat16
            # vcache: Value tensor for attention computation in paged format.
            #         Constrainst the unused slots in last block of vcache for each request to be set zeros.
            #     Shape: [num_blocks, block_size, num_head_kv, num_dim_v]
            #     Dtype: bfloat16
            # cu_seqlens_q: start_seq_q for each batch
            #     Shape: [num_batch + 1]
            #     Dtype: int32
            # block_ids: kvcache page block index tensor for get paged kvcache.
            #     Shape: [num_batch, max_blocks]
            #     Dtype: int32
            # seqlens_kvcache: number tokens in kvcache before cur iteration.
            #     Shape: [num_batch]
            #     Dtype: int32
            # max_seqlens_q: max seqlens amang all batchs
            print("***********HPC attention calculate begin***********")
            output_prefill = hpc.attention_with_kvcache_prefill_bf16(  
                q=prefill_query,  
                kcache=prefill_key,  
                vcache=prefill_value,  
                cu_seqlens_q=attn_metadata.query_start_loc,
                block_ids=prefill_block_ids,
                seqlens_kvcache=prefill_num_seq_kvcache,  
                max_seqlens_q=attn_metadata.max_query_len
            )
            print("***********HPC attention calculate end***********")
            output_prefill_reshaped = output_prefill.view(-1, self.num_heads * self.head_size)
            output[num_decode_tokens:] = output_prefill_reshaped.contiguous()
        print("***********HPC attention backend end***********")
        return output
  
class HPCAttentionMetadataBuilder(AttentionMetadataBuilder[HPCAttentionMetadata]):  
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.NEVER  
    reorder_batch_threshold: int = 1  
      
    def __init__(  
        self,  
        kv_cache_spec: AttentionSpec,  
        layer_names: list[str],  
        vllm_config: VllmConfig,  
        device: torch.device,  
    ):  
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)  
        self.block_size = vllm_config.cache_config.block_size
        assert self.block_size == BLOCK_SIZE, f"HPC attention requires block size {BLOCK_SIZE}, got {self.block_size}"
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):    
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (    
            split_decodes_and_prefills(common_attn_metadata)    
        )    
        print("***********HPC attention backend metadata build***********")
        return HPCAttentionMetadata(
            block_size=self.block_size,
            num_decodes=num_decodes,  
            num_prefills=num_prefills,  
            num_decode_tokens=num_decode_tokens,  
            num_prefill_tokens=num_prefill_tokens,  
            num_reqs=common_attn_metadata.num_reqs,  
            max_query_len=common_attn_metadata.max_query_len,   
            query_start_loc=common_attn_metadata.query_start_loc,  
            seq_lens=common_attn_metadata.seq_lens,  
            block_table=common_attn_metadata.block_table_tensor,  
            slot_mapping=common_attn_metadata.slot_mapping
        )