from setuptools import setup  
  
setup(  
    name="vllm_hpc_ops",  
    version="0.1.0",  
    packages=["vllm_hpc_ops"],  
    entry_points={  
        "vllm.general_plugins": [  
            "hpc_ops = vllm_hpc_ops.register:register"  
        ]  
    }
)
