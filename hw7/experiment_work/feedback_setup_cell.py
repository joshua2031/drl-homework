import os
from pathlib import Path
comparison_aid = '# Display-only comparison aid and annotation provenance; no learning changes.\nimport json\nimport time\nfrom pathlib import Path\nimport numpy as np\nfrom PIL import Image, ImageDraw\nfrom jinja2 import DictLoader\nfrom deep_rl.scripts import run_hw7 as hw\n\nout = Path(\'../../data\') / (\'visual_feedback_\' + time.strftime(\'%Y%m%d_%H%M%S\'))\nout.mkdir(parents=True, exist_ok=True)\noriginal_save = hw.save_videos_to_upload\n\ndef save_with_frames(trajs, prefix=\'video\', max_videos=100, fps=30):\n    Path(hw.UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)\n    for i,traj in enumerate(trajs[:max_videos]):\n        frames=traj[\'image_obs\']\n        ids=np.linspace(0,len(frames)-1,10,dtype=int)\n        sheet=Image.new(\'RGB\',(500,236),\'white\')\n        draw=ImageDraw.Draw(sheet)\n        for j,k in enumerate(ids):\n            x,y=(j%5)*100,(j//5)*118\n            sheet.paste(Image.fromarray(frames[k]).resize((100,100)),(x,y))\n            draw.text((x+2,y+102),f\'f{k} {k/fps:.2f}s\',fill=\'black\')\n        name=f\'{prefix}_{i}.mp4.png\'\n        sheet.save(Path(hw.UPLOAD_FOLDER)/name)\n        sheet.save(out/name)\n    return original_save(trajs,prefix,max_videos,fps)\n\nhw.save_videos_to_upload=save_with_frames\noriginal_feedback=hw.app.view_functions[\'feedback\']\ndef record_feedback():\n    if hw.global_itr != hw.max_itr and hw.video_1 is not None and hw.video_2 is not None:\n        row={\'iteration\':hw.global_itr,\'left\':hw.video_1[0],\'right\':hw.video_2[0],\n             \'preference\':hw.request.get_json().get(\'selected_video\'),\n             \'criterion_source\':\'visual comparison of recorded rollouts\'}\n        with (out/\'preferences.jsonl\').open(\'a\') as f: f.write(json.dumps(row)+\'\\n\')\n    return original_feedback()\nhw.app.view_functions[\'feedback\']=record_feedback\nhw.app.jinja_loader=DictLoader({\'index.html\':\'\'\'<!doctype html><html><head><meta charset="utf-8"><style>\nbody{font-family:Arial,sans-serif;background:#edf4ff;margin:12px;text-align:center}\nh2{margin:12px}.pairs{display:flex;justify-content:center;gap:20px}.box{width:48%;max-width:540px}\nimg{width:100%;border:2px solid #8ab9ed}video{width:160px;height:160px}\nbutton{font-size:20px;padding:12px 22px;border:0;border-radius:8px;background:#2276ca;color:white;margin:8px;cursor:pointer}\np{margin:8px} .status{font-size:20px}\n</style></head><body><h2>RLHF Rollout Comparison</h2>\n{% if done %}<p>Finished! Click Finish to end the experiment.</p><button onclick="submitFeedback(-1)">Finish</button>\n{% elif video1 and video2 %}\n<p class="status">Iteration {{ iteration }} / {{ max_itr }} · Annotation {{ current_step }} / {{ total_step }}</p>\n<div class="pairs"><div class="box"><h3>Left: {{ video1 }}</h3>\n<img alt="Left trajectory chronological frames" src="{{ url_for(\'static\',filename=\'uploads/\'+video1+\'.png\') }}">\n<video controls autoplay muted loop><source src="{{ url_for(\'static\',filename=\'uploads/\'+video1) }}" type="video/mp4"></video><br>\n<button onclick="submitFeedback(0)">⬅️ Select Left</button></div>\n<div class="box"><h3>Right: {{ video2 }}</h3>\n<img alt="Right trajectory chronological frames" src="{{ url_for(\'static\',filename=\'uploads/\'+video2+\'.png\') }}">\n<video controls autoplay muted loop><source src="{{ url_for(\'static\',filename=\'uploads/\'+video2) }}" type="video/mp4"></video><br>\n<button onclick="submitFeedback(1)">➡️ Select Right</button></div></div>\n<button onclick="submitFeedback(0.5)">😐 Neutral</button><p>Frames show the full trajectory in chronological order; videos show the final two seconds.</p>\n{% else %}<p class="status">Waiting for new rollouts... Iteration {{ iteration }} / {{ max_itr }}</p>{% endif %}\n<script>function submitFeedback(v){document.querySelectorAll(\'button\').forEach(b=>b.disabled=true);fetch(\'/feedback\',{method:\'POST\',headers:{\'Content-Type\':\'application/json\'},body:JSON.stringify({selected_video:v})}).then(()=>location.reload());}\n{% if not (video1 and video2) and not done %}setTimeout(()=>location.reload(),2000);{% endif %}</script></body></html>\'\'\'})\n'
Path('deep_rl/scripts/comparison_aid.py').write_text(comparison_aid)
wrapper=Path('deep_rl/scripts/run_recorded_hw7.py')
wrapper_text=wrapper.read_text()
if 'import comparison_aid' not in wrapper_text:
    wrapper.write_text(wrapper_text.replace('hw.main()', 'import comparison_aid\nhw.main()'))

import shlex
import socket
import subprocess
import time
from pathlib import Path

from google.colab import output


def run_feedback(command):
    with socket.socket() as connection:
        if connection.connect_ex(("127.0.0.1", 5000)) == 0:
            raise RuntimeError("A feedback server is already running.")

    log_path = Path("data") / f"feedback_{time.time_ns()}.log"
    log_path.parent.mkdir(exist_ok=True)
    start = time.monotonic()

    with log_path.open("w") as log:
        process = subprocess.Popen(
            [str(Path(os.environ["VIRTUAL_ENV"]) / "bin/python"), "-u", *command],
            cwd="deep_rl/scripts",
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(120):
                if process.poll() is not None:
                    raise RuntimeError(f"Experiment exited. See {log_path}")
                with socket.socket() as connection:
                    if connection.connect_ex(("127.0.0.1", 5000)) == 0:
                        break
                time.sleep(1)
            else:
                raise RuntimeError(f"Feedback server did not start. See {log_path}")

            print(f"Training log: {log_path}")
            output.serve_kernel_port_as_iframe(5000, height=850)
            process.wait()
            if process.returncode != 0:
                raise RuntimeError(f"Experiment exited with {process.returncode}. See {log_path}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            elapsed = (time.monotonic() - start) / 60
            print(f"Elapsed time (including feedback): {elapsed:.2f} minutes")
