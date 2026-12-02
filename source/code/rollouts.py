"""Shared helpers for showing episodes as videos inside a notebook."""

import numpy as np


def show_rollouts(
    frames_by_title,
    interval_ms=250,
    num_columns=None,
    panel_size=4.5,
    dpi=None,
    title_fontsize=10,
    quality=60,
    save_dir=None,
    loop=True,
):
    """Display episodes side by side as a JPEG video inside a notebook.

    Every time step becomes one JPEG picture with all the episodes in a grid.
    The pictures are embedded in the notebook output and played by a small
    player with a play button and a slider. JPEG keeps the output light, so
    even a large grid of long episodes stays far below the size limit of
    matplotlib animations.

    Parameters
    ----------
    frames_by_title : dict or list of tuple
        Maps a title to the list of RGB frames returned by ``run_episode``.
        A list of ``(title, frames)`` pairs is accepted too, so that titles
        may repeat. Shorter episodes hold their last frame until the longest
        one ends.
    interval_ms : int
        Delay between frames in milliseconds.
    num_columns : int, optional
        Number of panels per row. By default all episodes share one row.
    panel_size : float
        Width and height of one panel in inches.
    dpi : int, optional
        Pixels per inch (100 by default): ``panel_size * dpi`` is the width of
        a panel in pixels.
    title_fontsize : float
        Font size of the panel titles, in points at ``dpi``.
    quality : int
        JPEG quality, from 1 (smallest files) to 95 (best pictures).
    save_dir : str or pathlib.Path, optional
        If given, the JPEG pictures are also written there, as
        ``step_0000.jpg``, ``step_0001.jpg``, ...
    loop : bool
        Restart after the final frame. If false, stop on that frame.

    Returns
    -------
    IPython.display.HTML
        The player, with the pictures embedded.
    """
    import base64
    import io
    import json
    import uuid
    from pathlib import Path

    from IPython.display import HTML
    from PIL import Image, ImageDraw, ImageFont

    if isinstance(frames_by_title, dict):
        frames_by_title = list(frames_by_title.items())
    titles = [title for title, _ in frames_by_title]
    all_frames = [frames for _, frames in frames_by_title]
    num_frames = max(len(frames) for frames in all_frames)
    num_columns = num_columns or len(titles)
    num_rows = -(-len(titles) // num_columns)

    pixels_per_inch = dpi or 100
    panel = int(panel_size * pixels_per_inch)
    font_pixels = max(8, round(title_fontsize * pixels_per_inch / 72))
    bar = round(font_pixels * 1.8)
    try:
        font = ImageFont.load_default(size=font_pixels)
    except TypeError:  # Pillow before 10.1 has one fixed size
        font = ImageFont.load_default()

    def position(index):
        row, column = divmod(index, num_columns)
        return column * panel, row * (panel + bar)

    background = Image.new(
        "RGB", (num_columns * panel, num_rows * (panel + bar)), (20, 24, 23)
    )
    draw = ImageDraw.Draw(background)
    for index, title in enumerate(titles):
        x, y = position(index)
        draw.text((x + 4, y + bar // 6), title, fill=(244, 244, 240), font=font)

    jpegs = []
    for step in range(num_frames):
        picture = background.copy()
        for index, frames in enumerate(all_frames):
            tile = Image.fromarray(frames[min(step, len(frames) - 1)])
            if tile.size != (panel, panel):
                tile = tile.resize((panel, panel), Image.LANCZOS)
            x, y = position(index)
            picture.paste(tile, (x, y + bar))
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=quality, optimize=True)
        jpegs.append(buffer.getvalue())

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for step, jpeg in enumerate(jpegs):
            (save_dir / f"step_{step:04d}.jpg").write_bytes(jpeg)

    encoded = [base64.b64encode(jpeg).decode("ascii") for jpeg in jpegs]
    player_id = "rollouts-" + uuid.uuid4().hex[:8]
    return HTML(
        f"""
<div id="{player_id}" style="max-width:100%">
  <img style="display:block;max-width:100%" alt="rollouts">
  <div style="display:flex;align-items:center;gap:8px;margin-top:4px">
    <button type="button">pause</button>
    <input type="range" min="0" max="{num_frames - 1}" value="0" style="flex:1">
    <span></span>
  </div>
</div>
<script>
(function () {{
  const frames = {json.dumps(encoded)};
  const loop = {str(loop).lower()};
  const root = document.getElementById("{player_id}");
  const image = root.querySelector("img");
  const button = root.querySelector("button");
  const slider = root.querySelector("input");
  const label = root.querySelector("span");
  let step = 0, timer = null;
  function show(index) {{
    step = index;
    image.src = "data:image/jpeg;base64," + frames[index];
    slider.value = index;
    label.textContent = (index + 1) + " / " + frames.length;
  }}
  function play() {{
    if (step === frames.length - 1) show(0);
    timer = setInterval(function () {{
      if (step + 1 === frames.length && !loop) pause();
      else show((step + 1) % frames.length);
    }}, {interval_ms});
    button.textContent = "pause";
  }}
  function pause() {{
    clearInterval(timer);
    timer = null;
    button.textContent = "play";
  }}
  button.onclick = function () {{ if (timer) pause(); else play(); }};
  slider.oninput = function () {{ pause(); show(Number(slider.value)); }};
  show(0);
  play();
}})();
</script>
"""
    )


def _curve_panel_frames(
    curve, end_step, num_frames, stride, y_min, y_max, label_at, curve_color, size
):
    """Pictures of a panel with one curve, a marker at the current step and a label.

    ``curve[step]`` is the value after ``step`` steps; the horizontal axis
    always spans ``len(curve) - 1`` steps and the vertical axis ``y_min .. y_max``.
    Picture ``i`` shows step ``i * stride``; the last picture shows
    ``end_step``. ``label_at(step)`` gives the text of a picture.
    """
    import matplotlib.pyplot as plt

    x_max = len(curve) - 1
    figure, axis = plt.subplots(figsize=(1, 1), dpi=size)
    figure.patch.set_facecolor("#2B3B38")
    axis.set_facecolor("#2B3B38")
    axis.plot(np.arange(x_max + 1), curve, color=curve_color, linewidth=1.2)
    axis.set_xlim(0, x_max)
    axis.set_ylim(y_min, y_max)
    axis.tick_params(colors="#9AA39F", labelsize=5, length=2)
    for side in axis.spines.values():
        side.set_color("#5C6A66")
    axis.set_xlabel("step", color="#9AA39F", fontsize=5, labelpad=1)
    marker = axis.axvline(0, color="#D6D963", linewidth=0.8)
    label = axis.text(
        0.97, 0.95, "", transform=axis.transAxes, ha="right", va="top",
        color="#F4F4F0", fontsize=9, fontweight="bold",
    )
    figure.subplots_adjust(left=0.2, right=0.97, top=0.97, bottom=0.17)
    pictures = []
    for index in range(num_frames):
        last = index == num_frames - 1
        step = end_step if last else min(index * stride, end_step)
        marker.set_xdata([step, step])
        label.set_text(label_at(step))
        figure.canvas.draw()
        pictures.append(np.asarray(figure.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(figure)
    return pictures


def survival_panel_frames(
    episode_rewards, died, num_frames, stride, x_max, size=216
):
    """Pictures of a panel that counts the agents that are still alive.

    The panel shows the survival curve (how many agents are alive after every
    step), a marker at the current step and the number of agents alive as
    ``N/total``. It is meant to be played next to episodes whose frames were
    taken every ``stride`` steps, so that both move at the same speed.

    Parameters
    ----------
    episode_rewards : list of numpy.ndarray
        Rewards of the steps of every game. The length of an array is the
        number of steps the agent played.
    died : numpy.ndarray
        Boolean array, whether every agent died. An agent that did not die is
        counted as alive until the end.
    num_frames : int
        Number of pictures to return. The last one is the end of the video.
    stride : int
        Number of steps between two pictures.
    x_max : int
        Number of steps on the horizontal axis. Use the same value for every
        panel that should be compared.
    size : int
        Width and height of a picture in pixels.

    Returns
    -------
    list of numpy.ndarray
        ``num_frames`` RGB pictures of shape ``(size, size, 3)``.
    """
    lifetimes = np.array([len(rewards) for rewards in episode_rewards])
    total = len(lifetimes)

    def alive_after(step):
        return int(np.sum((lifetimes > step) | ~died))

    curve = [alive_after(step) for step in range(x_max + 1)]
    return _curve_panel_frames(
        curve=curve,
        end_step=int(lifetimes.max()),
        num_frames=num_frames,
        stride=stride,
        y_min=0,
        y_max=total * 1.05,
        label_at=lambda step: f"{alive_after(step)}/{total}\nalive",
        curve_color="#94C0CC",
        size=size,
    )


def reward_panel_frames(
    episode_rewards, num_frames, stride, x_max, y_min, y_max, size=216
):
    """Pictures of a panel with the average reward collected so far.

    The curve is the average over all games of the reward collected during the
    first ``step`` steps. A game that is over keeps its final reward. The panel
    has the same layout and timing as ``survival_panel_frames``.

    Parameters
    ----------
    episode_rewards : list of numpy.ndarray
        Rewards of the steps of every game.
    num_frames, stride, size : int
        As in ``survival_panel_frames``.
    x_max : int
        Number of steps on the horizontal axis.
    y_min, y_max : float
        Bottom and top of the vertical axis. Use the same values for every
        reward panel that should be compared.

    Returns
    -------
    list of numpy.ndarray
        ``num_frames`` RGB pictures of shape ``(size, size, 3)``.
    """
    steps = np.arange(x_max + 1)
    collected = [
        np.concatenate([[0.0], np.cumsum(rewards)]) for rewards in episode_rewards
    ]
    curve = np.mean(
        [reward[np.minimum(steps, len(reward) - 1)] for reward in collected],
        axis=0,
    )
    return _curve_panel_frames(
        curve=curve,
        end_step=max(len(rewards) for rewards in episode_rewards),
        num_frames=num_frames,
        stride=stride,
        y_min=y_min,
        y_max=y_max,
        label_at=lambda step: f"{curve[min(step, x_max)]:.0f}\navg return",
        curve_color="#FAD48B",
        size=size,
    )
