# vllm_hpc_ops/register.py  
def register():  
    """注册HPC-Ops到vLLM"""  
    from vllm.v1.attention.backends.registry import (  
        AttentionBackendEnum, register_backend  
    )  
    from vllm.model_executor.custom_op import CustomOp  
      
    # 注册AttentionBackend  
    register_backend(  
        AttentionBackendEnum.CUSTOM,  
        "vllm_hpc_ops.attention.HPCAttentionBackend"  
    ) 
    print("CUSTOM registered to: ", AttentionBackendEnum.CUSTOM.get_path())
      
    
