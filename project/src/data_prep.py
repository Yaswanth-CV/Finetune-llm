import json
import os

def create_dataset_file(data, output_path):
    """Saves the data list as a JSONL file (or standard JSON format)."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"Created {output_path} with {len(data)} rows.")

def main():
    print("Generating Phuket Cultural dataset in Alpaca Format...")
    
    # 16-row dataset based on the paper's context (Phuket Culture)
    full_data_16 = [
        {
            "instruction": "Explain the history of the Yaya traditional outfit.",
            "input": "",
            "output": "The Yaya outfit is a traditional dress worn by women in Phuket, featuring intricate lace, vibrant colors, and reflecting the rich cultural heritage and Sino-Portuguese influence in the region."
        },
        {
            "instruction": "What is the Phuket Vegetarian Festival?",
            "input": "",
            "output": "The Phuket Vegetarian Festival is an annual nine-day event celebrating the Nine Emperor Gods, where participants observe a strict vegetarian diet to purify the body and mind. It is famous for its elaborate street processions and firewalking."
        },
        {
            "instruction": "Describe the traditional architecture found in Phuket Old Town.",
            "input": "",
            "output": "Phuket Old Town features distinctive Sino-Portuguese architecture, characterized by colorful two-story shophouses, arched doorways, narrow frontages but deep interiors, and covered walkways known as 'five-foot ways'."
        },
        {
            "instruction": "What is Moo Hong?",
            "input": "",
            "output": "Moo Hong is a traditional Phuket dish consisting of braised pork belly slow-cooked in a sweet and savory sauce made from soy sauce, garlic, black pepper, and palm sugar. It reflects Hokkien Chinese culinary influences."
        },
        {
            "instruction": "Who are Thao Thep Kasattri and Thao Sri Sunthon?",
            "input": "",
            "output": "They are revered heroines in Phuket's history who rallied the local population to successfully defend the island against a Burmese invasion in 1785 after the island's governor passed away."
        },
        {
            "instruction": "What is the significance of the Sarasin Bridge?",
            "input": "",
            "output": "Sarasin Bridge is the first bridge built to connect Phuket Island to mainland Thailand (Phang Nga province). It holds historical and cultural significance as the vital link tying the island to the rest of the country."
        },
        {
            "instruction": "Explain the Peranakan culture in Phuket.",
            "input": "",
            "output": "The Peranakan or 'Baba-Nyonya' culture in Phuket is a unique blend of Chinese and local Thai heritage, resulting from early Chinese immigrants (mostly Hokkien) marrying local women. It heavily influences Phuket's food, clothing, and architecture."
        },
        {
            "instruction": "What is Oh Aew?",
            "input": "",
            "output": "Oh Aew is a traditional Phuket shaved ice dessert. It features clear jelly made from banana seeds (oh-aew seeds) and serves as a refreshing treat to combat the island's tropical heat."
        },
        {
            "instruction": "Describe the Chalong Temple (Wat Chalong).",
            "input": "",
            "output": "Wat Chalong is the largest, most revered, and most visited Buddhist temple in Phuket. It is famously associated with Luang Pho Cham and Luang Pho Chuang, highly respected monks who helped lead the citizens against the Chinese Coolie Rebellion in 1876."
        },
        {
            "instruction": "Translate 'Ma-Nao' in local Phuket context if applicable.",
            "input": "Thai regional dialect comparison.",
            "output": "In standard Thai, 'Ma-Nao' means lime. However, the local Phuket dialect (Phasa Tai) often incorporates Hokkien loanwords and unique intonations, giving local speech a distinct rhythm compared to standard Thai."
        },
        {
            "instruction": "What is the traditional tin mining heritage of Phuket?",
            "input": "",
            "output": "Phuket was once a global hub for tin mining, which drew thousands of Chinese immigrants to the island in the 19th century. This industry generated the wealth that built the Sino-Portuguese mansions in Old Town."
        },
        {
            "instruction": "How is the local Phuket pineapple different?",
            "input": "",
            "output": "The Phuket pineapple is a specific GI (Geographical Indication) product known for its extremely crunchy core, intense sweetness, and fragrant aroma, grown specifically in the island's soil."
        },
        {
            "instruction": "What is 'Ang Ku Khao'?",
            "input": "",
            "output": "Ang Ku, also known as Red Tortoise Cake, is a traditional Chinese pastry eaten in Phuket. It has a soft, sticky skin wrapped around a sweet filling and is molded into the shape of a tortoise shell to symbolize longevity."
        },
        {
            "instruction": "Explain the role of the 'Amah' in historic Phuket households.",
            "input": "",
            "output": "In traditional Sino-Thai households in Phuket, the 'Amah' (grandmother) was the matriarch who held significant authority, preserving cultural traditions, family recipes, and the unique Baba dialect."
        },
        {
            "instruction": "What is 'Lard Yai'?",
            "input": "",
            "output": "Lard Yai is the famous Sunday walking street market set up along Thalang Road in Phuket Old Town. It showcases local handicrafts, Baba-Nyonya food, and live music against the backdrop of historic shophouses."
        },
        {
            "instruction": "Describe the significance of Promthep Cape.",
            "input": "",
            "output": "Promthep Cape, located at the southernmost tip of Phuket, is famous for offering the most spectacular sunset views in Thailand and holds cultural significance as a landmark for sailors and locals."
        }
    ]

    # The paper explicitly states testing 16-row, 8-row, and 4-row datasets
    data_16 = full_data_16
    data_8 = full_data_16[:8]
    data_4 = full_data_16[:4]

    # Save them locally into the data/ directory
    create_dataset_file(data_16, "data/dataset_16.json")
    create_dataset_file(data_8, "data/dataset_8.json")
    create_dataset_file(data_4, "data/dataset_4.json")
    
    print("\nSuccessfully generated datasets! These match the Alpaca format for Supervised Fine-Tuning.")

if __name__ == "__main__":
    main()
