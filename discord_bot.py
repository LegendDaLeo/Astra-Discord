import discord
import torch, torch.nn as nn, torch.nn.functional as F
import json, re, os, gdown

# ===== DRIVE SE DOWNLOAD =====
if not os.path.exists("astra_model.pt"):
    print("Model Drive se download ho raha hai...")
    gdown.download(id="144SbXQJOcaLVzWS77cFrXkaH6lBIDflx", output="astra_model.pt", fuzzy=True)
    print("Model download ho gaya!")

if not os.path.exists("vocab.json"):
    print("Vocab Drive se download ho raha hai...")
    gdown.download(id="1Q4ozslI7708Pc1LO-fJfGq6BXJdl7ilV", output="vocab.json", fuzzy=True)
    print("Vocab download ho gaya!")

TOKEN = os.getenv("DISCORD_TOKEN", "APNA_TOKEN_YAHA_DAAL")

class AstraGPT(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=8, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=n_embd, nhead=n_head, dim_feedforward=2048, batch_first=True, dropout=0.1)
            for _ in range(n_layer)
        ])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)
    def forward(self, x, targets=None):
        B,T = x.shape
        h = self.token_emb(x) + self.pos_emb(torch.arange(T, device=x.device))
        mask = torch.triu(torch.ones(T,T,device=x.device)*float('-inf'), diagonal=1)
        for b in self.blocks:
            h = b(h, src_mask=mask)
        logits = self.head(self.ln(h))
        return logits, None
    def generate(self, x, max_new=25, temp=0.5):
        for _ in range(max_new):
            x_cond = x[:, -self.block_size:]
            logits,_ = self(x_cond)
            logits = logits[:, -1, :] / temp
            probs = F.softmax(logits, dim=-1)
            idx = torch.multinomial(probs, num_samples=1)
            x = torch.cat((x, idx), dim=1)
        return x

vocab = json.load(open("vocab.json"))["vocab"]
stoi = {w:i for i,w in enumerate(vocab)}
itos = {i:w for i,w in enumerate(vocab)}
device = 'cpu'
model = AstraGPT(len(vocab)).to(device)
model.load_state_dict(torch.load("astra_model.pt", map_location=device))
model.eval()
print("Astra ready!")

def get_reply(user_msg):
    clean = re.sub(r'<@!?\d+>', '', user_msg).strip()
    if not clean:
        clean = "hi"
    prompt = f"User: {clean}\nAstra:"
    words = re.findall(r"\w+|[?.!,:\n]", prompt.lower())
    x = torch.tensor([[stoi.get(w,0) for w in words]], dtype=torch.long).to(device)
    out = model.generate(x, max_new=25, temp=0.5)
    full = " ".join([itos[i] for i in out[0].tolist()])
    full = full.replace(" .",".").replace(" ?","?").replace(" ,",",").replace(" !","!")
    try:
        reply = full.split("astra:")[-1].split("user:")[0].strip()
    except:
        reply = full
    if not reply or len(reply) < 2:
        reply = "haan bhai bol, sun raha hu!"
    return reply

intents = discord.Intents.default()
intents.message_content = True
intents.messages = True
client = discord.Client(intents=intents)

@client.event
async def on_ready():
    print(f"Bot online hai: {client.user}")

@client.event
async def on_message(message):
    if message.author == client.user:
        return
    is_mentioned = client.user in message.mentions
    is_reply_to_bot = False
    if message.reference and message.reference.message_id:
        try:
            replied_msg = await message.channel.fetch_message(message.reference.message_id)
            if replied_msg.author == client.user:
                is_reply_to_bot = True
        except:
            pass
    if is_mentioned or is_reply_to_bot:
        async with message.channel.typing():
            reply = get_reply(message.content)
            await message.reply(reply)

client.run(TOKEN)
