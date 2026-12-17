from setuptools import setup, find_packages


zipage_packages = find_packages(include=["zipage", "zipage.*"])
nanovllm_packages = find_packages(where="third_party", include=["nanovllm", "nanovllm.*"])
all_packages = zipage_packages + nanovllm_packages 
package_dir = {}

for pkg in nanovllm_packages:
    package_dir[pkg] = f"third_party/{pkg.replace('.', '/')}"

setup(
    name="zipage",
    version="0.1.0",
    description="Zipage: Maintain High Request Concurrency for LLM Reasoning through Compressed PagedAttention",
    author="LiaoMengqi",
    url="https://github.com/LiaoMengqi/Zipage",
    packages=all_packages,
    package_dir=package_dir,
    package_data={
        "": ["*.so", "*.pyi", "*.typed"],
    },
    python_requires=">=3.12",
    entry_points={
        "console_scripts": [
            "zipage-chat=zipage.cli:main",
            "zipage-serve=zipage.serve_cli:main",
        ],
    },
    install_requires=[
        "torch>=2.6.0",
        "triton>=3.9.0",
        "transformers>=5.18.0",
        "safetensors>=0.4.0",
        "flash-attn>=2.6.0",
        "flash-linear-attention>=0.6.1",
        "datasets",
        "tqdm",
        "torchvision",
        "torchaudio",
    ]
)
