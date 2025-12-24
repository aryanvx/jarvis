import subprocess
import os
import json

os.makedirs('videos', exist_ok=True)

shorts = [
    'https://youtube.com/shorts/rKWMzbS2zU8',
    'https://youtube.com/shorts/E-4PSvI-6gc',
    'https://youtube.com/shorts/Ayy8vG9EMFY',
    'https://youtube.com/shorts/ejrUnFEJVAQ',
    'https://youtube.com/shorts/moW0goEOmsY',
]

for i, url in enumerate(shorts, 1):
    print(f"\n[{i}/{len(shorts)}] downloading {url}")
    
    try:
        result = subprocess.run(
            ['yt-dlp', '-j', url],
            capture_output=True,
            text=True,
            check=True
        )
        info = json.loads(result.stdout)
        title = info.get('title', 'unknown')
        print(f"title: {title}")
        
        subprocess.run([
            'yt-dlp',
            '-f', 'best[height<=720]',
            '-o', f'videos/{info["id"]}.mp4',
            url
        ], check=True)
        
        print(f"saved as videos/{info['id']}.mp4")
        
    except subprocess.CalledProcessError as e:
        print(f"failed: {e}")
    except Exception as e:
        print(f"error: {e}")