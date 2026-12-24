//! Pinned model packages and private inference runtimes.
use crate::catalog::ModelFile;
pub struct Package {
    pub id: &'static str,
    pub name: &'static str,
    pub source: &'static str,
    pub files: &'static [ModelFile],
}
pub static PACKAGES: &[Package] = &[
    Package {
        id: "wan-video",
        name: "Wan 2.1 · Text to video (local Vulkan)",
        source: "https://huggingface.co/Comfy-Org/Wan-2.1",
        files: &[
            ModelFile {
                name: "vulkan.zip",
                url: "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1300-43c763e/sd-master-43c763e-bin-win-vulkan-x64.zip",
                sha256: "cf6b9b5a947d8f718fa1a1473ebadcc82658d300082cb5eceb071ca72f06d3a5",
                size: 32961382,
            },
            ModelFile {
                name: "wan.safetensors",
                url: "https://huggingface.co/Comfy-Org/Wan-2.1/resolve/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
                sha256: "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5",
                size: 2838303560,
            },
            ModelFile {
                name: "vae.safetensors",
                url: "https://huggingface.co/Comfy-Org/Wan-2.1/resolve/ddc3310a3aea914622253a6ef0f14b114ef62f3d/split_files/vae/wan_2.1_vae.safetensors",
                sha256: "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b",
                size: 253815318,
            },
            ModelFile {
                name: "umt5.gguf",
                url: "https://huggingface.co/city96/umt5-xxl-encoder-gguf/resolve/b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7/umt5-xxl-encoder-Q4_K_M.gguf",
                sha256: "17cf97a5bbbc60a646d6105b832b6f657ce904a8a1ad970e4b59df0c67584a40",
                size: 3655145312,
            },
        ],
    },
    Package {
        id: "hq-runtime",
        name: "Object Selection runtime · CPU",
        source: "https://pypi.org/project/uv/0.14.0/",
        files: &[ModelFile {
            name: "uv.whl",
            url: "https://files.pythonhosted.org/packages/bf/58/06a44d31faa6c149eb8ff52b5f8788a1a7ab49a99600d648c49c96d0f53d/uv-0.14.0-py3-none-win_amd64.whl",
            sha256: "bf2aa77b0798ddc74520593c4a89f37deca603761eec08a792587a934f42ecb3",
            size: 15904029,
        }],
    },
    Package {
        id: "dino",
        name: "Grounding DINO Tiny · Object detection",
        source: "https://huggingface.co/IDEA-Research/grounding-dino-tiny",
        files: &[
            ModelFile {
                name: "config.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/config.json",
                sha256: "eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
                size: 1644,
            },
            ModelFile {
                name: "preprocessor_config.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/preprocessor_config.json",
                sha256: "8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
                size: 457,
            },
            ModelFile {
                name: "model.safetensors",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/model.safetensors",
                sha256: "1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
                size: 689359096,
            },
            ModelFile {
                name: "tokenizer_config.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/tokenizer_config.json",
                sha256: "d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
                size: 1237,
            },
            ModelFile {
                name: "tokenizer.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/tokenizer.json",
                sha256: "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
                size: 711396,
            },
            ModelFile {
                name: "vocab.txt",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/vocab.txt",
                sha256: "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
                size: 231508,
            },
            ModelFile {
                name: "special_tokens_map.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/special_tokens_map.json",
                sha256: "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
                size: 125,
            },
            ModelFile {
                name: "added_tokens.json",
                url: "https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/a2bb814dd30d776dcf7e30523b00659f4f141c71/added_tokens.json",
                sha256: "909e96cb32d92ce728a01bc99850cbba26196d74115c17ebeb019275412588f2",
                size: 82,
            },
        ],
    },
    Package {
        id: "hq",
        name: "SAM-HQ Base · Selection",
        source: "https://huggingface.co/syscv-community/sam-hq-vit-base",
        files: &[
            ModelFile {
                name: "config.json",
                url: "https://huggingface.co/syscv-community/sam-hq-vit-base/resolve/f906a2e3f60fda2f12eb717cef18614f66c43124/config.json",
                sha256: "3cbf6aa7445e19224e9f3d47faefcdb8c0efa015107de9527eef85be87879939",
                size: 1400,
            },
            ModelFile {
                name: "preprocessor_config.json",
                url: "https://huggingface.co/syscv-community/sam-hq-vit-base/resolve/f906a2e3f60fda2f12eb717cef18614f66c43124/preprocessor_config.json",
                sha256: "4d68d8d8ff5a3d813f02a1baef859d9ee82217998acd225b793fb6e9bd867bbc",
                size: 576,
            },
            ModelFile {
                name: "model.safetensors",
                url: "https://huggingface.co/syscv-community/sam-hq-vit-base/resolve/f906a2e3f60fda2f12eb717cef18614f66c43124/model.safetensors",
                sha256: "b3a4c62fa9ebff888b3a891010392b32233ec3dce12d2ece8e19c746ca71cb64",
                size: 379266384,
            },
        ],
    },
    Package {
        id: "matte",
        name: "ViTMatte Small · Edge refinement",
        source: "https://huggingface.co/hustvl/vitmatte-small-composition-1k",
        files: &[
            ModelFile {
                name: "config.json",
                url: "https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/6a58ad7646403c1df626fbd746900aec7361ea1d/config.json",
                sha256: "ae1006f5a83227048b563b2e60709d4203e432b2276949ebef41a8cfeeeaf45f",
                size: 837,
            },
            ModelFile {
                name: "preprocessor_config.json",
                url: "https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/6a58ad7646403c1df626fbd746900aec7361ea1d/preprocessor_config.json",
                sha256: "0db558038b96a3f5c97e46d4ec8966fcc479e9aa58a391bca60b5094a5f7fee0",
                size: 284,
            },
            ModelFile {
                name: "model.safetensors",
                url: "https://huggingface.co/hustvl/vitmatte-small-composition-1k/resolve/6a58ad7646403c1df626fbd746900aec7361ea1d/model.safetensors",
                sha256: "bda9289db1bb6762d978b42d1c62ae3f34daf7497171a347a1d09657efd788cb",
                size: 103294572,
            },
        ],
    },
];
