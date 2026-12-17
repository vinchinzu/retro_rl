"""Render the verified four-tape Toys TAS with a 20% runner sidebar."""

from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from retro_harness.repo import ensure_import_paths

ensure_import_paths()

from toys.video import font, format_rta
from toys.paths import RECORDINGS_DIR, ROMS_DIR, GAME_DIR
from toys.ram import get_wram, read_score, u16
from toys.scripts.run_segment import _make_retro_env
from toys.scripts.verify_factory import (
    factory_actions, cafeteria_actions, warehouse_actions, manhattan_actions,
)

OUT = RECORDINGS_DIR / 'tas'
WORK = OUT / 'render_19'
NAMES = ['Factory', 'Cafeteria', 'Warehouse', 'Manhattan']
TAPES = [factory_actions(), cafeteria_actions(), warehouse_actions(), manhattan_actions()]
ENDS = np.cumsum(list(map(len, TAPES))).tolist()
ACTIONS = np.concatenate(TAPES)
FINAL = 'ebf1dd88fa634ccc2d6db9fe3a399474833a80bb4b1345afce687882540ca121'


def capture(record):
    """One power-on. Only the controller and step calls advance the emulator."""
    env = _make_retro_env()
    stats = []
    try:
        with (WORK / 'game.rgb').open('wb' if record else 'rb') as rgb, (
            WORK / 'sound.pcm'
        ).open('wb' if record else 'rb') as pcm:
            for i, row in enumerate(ACTIONS, 1):
                env.em.set_button_mask(row)
                env.em.step()
                w = get_wram(env)
                digest = hashlib.sha256(w).hexdigest()
                if record:
                    rgb.write(env.em.get_screen().tobytes())
                    pcm.write(env.em.get_audio().astype('<i2', copy=False).tobytes())
                    stats.append([u16(w, a) for a in (
                        0x19A9, 0x168C, 0x168E, 0x187A, 0x188E, 0x1110, 0x1AF7, 0x18EA
                    )] + [digest])
                else:
                    stats.append(digest)
                if i % 10000 == 0:
                    print(i, digest[:12], flush=True)
            if digest != FINAL or read_score(w) != 49800:
                raise ValueError(f'Unexpected ending {digest}')
    finally:
        env.close()
    (WORK / ('stats.json' if record else 'check.json')).write_text(json.dumps(stats))



BG, CARD, WHITE, GRAY = '#101522', '#1c2537', '#f3f6fc', '#aabbd2'
MINT, GOLD = '#60ecc4', '#ffca6a'


@lru_cache(None)
def face(size, bold=False):
    path = Path('/usr/share/fonts/noto') / ('NotoSans-Bold.ttf' if bold else 'NotoSans-Regular.ttf')
    return ImageFont.truetype(str(path), size) if path.exists() else font(size, bold)


@lru_cache(512)
def stamp(value, size, color):
    tile = Image.new('RGB', (round(size * 0.6), size + 10), BG)
    ImageDraw.Draw(tile).text((0, 0), value, color, font(size, True), anchor='la')
    return tile


def digits(im, x, y, value, size, color=WHITE):
    for ch in value:
        tile = stamp(ch, size, color)
        im.paste(tile, (x, y))
        x += tile.width


@lru_cache(128)
def panel(level, note, done):
    im = Image.new('RGB', (320, 1120), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 319, 6), MINT)
    def label(x, y, s, size=17, color=GRAY):
        d.text((x, y), s, color, face(size, True), anchor='la')
    label(22, 27, 'TOYS', 34, WHITE)
    label(178, 39, 'SNES   /   TAS', 18, MINT)
    label(22, 91, 'POWER-ON   /   60 FPS')
    label(22, 195, 'FRAME')
    label(22, 254, 'SPLITS', 17, MINT)
    label(203, 254, 'SEGMENT', 17)
    for j, name in enumerate(NAMES):
        y = 294 + j * 42
        active = j == level and not done
        label(22, y, name, 21, GOLD if active else WHITE if j <= level else GRAY)
        if not active:
            clock = format_rta(len(TAPES[j]) / 60) if j <= level else '–'
            d.text((298, y), clock, MINT if j <= level else GRAY, font(21, True), anchor='rt')
    d.line((22, 471, 298, 471), CARD, 2)
    label(22, 494, 'CAMERAS' if level < 3 else 'BATTERY')
    label(171, 494, 'BALLS' if level < 3 else 'HITS')
    d.rounded_rectangle((15, 587, 304, 825), 14, CARD)
    title, body = note
    label(32, 608, title, 17, GOLD)
    line, y = '', 648
    for word in body.split():
        trial = (line + ' ' + word).strip()
        if d.textlength(trial, face(21)) > 254:
            d.text((32, y), line, WHITE, face(21), anchor='lt')
            line, y = word, y + 28
        else:
            line = trial
    if y > 790:
        raise ValueError(body)
    d.text((32, y), line, WHITE, face(21), anchor='lt')
    label(22, 854, 'CONTROLLER   /   P1')
    label(22, 995, 'COLD BOOT   ×   2', 18, MINT)
    label(22, 1031, '0 RAM edits    0 state loads', 18, WHITE)
    label(22, 1067, 'WRAM match', 16)
    return im


@lru_cache(128)
def pad(mask):
    im = Image.new('RGB', (280, 86), BG)
    d = ImageDraw.Draw(im)
    for j, (key, bit) in enumerate(zip(
        'UP DN LT RT SEL ST B Y A X L R'.split(), [4,5,6,7,2,3,0,1,8,9,10,11]
    )):
        x, y = j % 6 * 47, j // 6 * 44
        on = mask & (1 << bit)
        d.rounded_rectangle((x, y, x + 42, y + 37), 7, MINT if on else CARD)
        d.text((x + 21, y + 18), key, BG if on else GRAY, font(16, True), anchor='mm')
    return im

# Frame numbers count from power-on. Camera numbers here are one-based.
NOTES = {
    1: ('THE ROUTE', 'Break 16 cameras, then fly across Manhattan. The timer includes boot and the final shutdown.'),
    700: ('REPLAY CHECK', 'Two cold boots, same inputs. The code below shows the first digits of each frame’s WRAM hash.'),
    1410: ('FACTORY ROUTE', 'Skip camera 1 for now. The route goes 2, 4, 6, 5, 3, 1 to finish near the elevator.'),
    2150: ('FIRST DETOUR', 'Watch the carousel. Picking up 16 bowling balls here buys one-hit kills on ground enemies.'),
    2960: ('TARGET PRIORITY', 'Ignore the green tanks at first. They can’t take damage until the outer guards are gone.'),
    3540: ('ELECTRIC FLOOR', 'The floor stays live until the last tank falls. Hug the perimeter, then cut straight to the pole.'),
    4030: ('WATER FIGHT', 'Spray both eyes to open the shutter. Aim down at the lens as it opens to start dealing damage.'),
    4600: ('AMMO ROUTE', 'One camera down. Watch the ball count jump when Leslie picks up the box after the fight.'),
    5210: ('CAMERA 4', 'The next camera is close. A fast approach only pays off once the defenders are out of the way.'),
    5766: ('AIM AHEAD', 'The crosshair takes time to travel. Aiming ahead of the scroll keeps the stream on the moving target.'),
    6500: ('STOCKPILE', '48 balls in reserve. That gives us room to spend ammo on the longer trip to camera 6.'),
    7620: ('FIRING LINE', 'Peanuts fly 16 pixels above Leslie’s feet. Line up vertically before turning to fire.'),
    8920: ('INPUT TIMING', 'The game checks peanut fire every other frame. Holding A for two frames covers either phase.'),
    10000: ('TANK RANGE', 'A tank’s horizontal shot reaches 120 pixels. Back out beyond that line to set up the next approach.'),
    11100: ('HALFWAY', 'Camera 6 is only the third stop. The route doubles back through 5 and 3 before taking out 1.'),
    11900: ('FIRST DEATH', 'Watch the life counter. This costs a life, but the three cameras already destroyed stay down.'),
    12900: ('ROUTE RISK', 'Dying partway through a fight can bring defenders back. A cleared camera is a safer point to lose a life.'),
    14100: ('CAMERA 5', 'This is the longest gap between Factory clears. The second death leaves three lives for the exit.'),
    15350: ('CLOSE THE GAP', 'Once the tanks drop, move in. The pole starts the water fight as soon as Leslie reaches it.'),
    16100: ('LENS DAMAGE', 'The lens has 144 units of damage to deal. Time spent spraying a closed shutter won’t help.'),
    16800: ('HELICOPTER LINE', 'The approach near x 1,100 and y 348 gets Leslie past the helicopter on the way to camera 3.'),
    17820: ('CAMERA 3', 'Five down after this lens. Leaving camera 1 until last cuts the trip back to the exit.'),
    18600: ('FINAL PICKUP', 'Watch the ammo refill. The Factory route carries bowling balls into the Cafeteria.'),
    19700: ('LAST GUARDS', 'The last fight has the same two gates. Clear the outer ring, then turn on the tanks.'),
    20400: ('CAMERA 1', 'That completes the loop. The clock keeps running through the camera animation and the elevator.'),
    21340: ('EXIT LINE', 'Hold right into the elevator. This skips a navigation loop and brings 36 balls into the next room.'),
    22340: ('CAFETERIA ROUTE', 'Four cameras in order this time. Spend the ammo bank here and carry nine balls into the Warehouse.'),
    23200: ('RNG  /  SPAWNS', 'Earlier inputs can change spawns across the elevator, even when Leslie enters at the same coordinates.'),
    24100: ('MOVING TARGETS', 'Watch the aim shift from eye to lens. Starting that move early saves travel time once the shutter opens.'),
    24900: ('DIRECT APPROACH', 'For the next three cameras, go straight to the pole as soon as the defenders fall.'),
    25900: ('WEAPON CHOICE', 'Roll through ground defenders. Switch to peanuts when the threat is airborne.'),
    26930: ('CAMERA 2', 'A moving elephant makes it easy to waste water. Lead the target instead of following the last splash.'),
    27800: ('REPLAY CHECK', 'Each lit key is an actual pad input. A steady light means a hold. The full input tape travels with this run.'),
    28900: ('DAMAGE WINDOW', 'The inner tanks wake up together. Shots spent on them before the outer ring falls do no damage.'),
    30100: ('CAMERA 3', 'One fight left after this. Watch for the short move upward that sets up the last approach.'),
    31200: ('18 FRAMES', 'Move up for just 0.30 seconds from (1270, 1315). That lines up the last Cafeteria fight.'),
    32500: ('LAST LENS', 'Four cameras here versus six in each neighboring level. This is the fastest ground split.'),
    33200: ('EXTRA LIFE', 'Three lives become four on the way out. The next level starts with full power but just nine balls.'),
    34149: ('WAREHOUSE ROUTE', 'Clear two cameras up top, two in the middle and two below. The real puzzle is finding the way down.'),
    35000: ('NINE BALLS', 'Spend them now. The first box unlocks when this camera falls and gives 24 rounds to the selected toy.'),
    35840: ('REFILL SETUP', 'Watch the ammo count after the lens breaks. Select bowling balls before walking over the box.'),
    36600: ('THE 25 RULE', 'Two balls become 26. A box refuses a pickup that would reach 50, so arrive with 25 or fewer.'),
    37600: ('TOP FLOOR', 'This second camera has 13 defenders. Bowling balls take out ground targets in one hit.'),
    38800: ('CAMERA 2', 'Another refill is coming. Spend down to 16 and the next box brings the count back to 40.'),
    39800: ('THE LONG WAY', 'The only way into the corridor is on the far left. The drop to the next floor is on the far right.'),
    40800: ('FIRE AHEAD', 'Hold peanuts and shoot down the corridor. This crossing takes 2,335 frames without losing a life.'),
    41900: ('NARROW DROP', 'The way down opens between x 2,416 and 2,512. From there, take the right camera first.'),
    42800: ('MIDDLE RIGHT', 'Just eight defenders here. Save enough ammo for the return trip across the middle floor.'),
    43600: ('CAMERA 3', 'The spray route compares 32 candidate paths at a time during planning. Playback uses only the chosen inputs.'),
    44600: ('RETURN TRIP', 'Head back left for camera 4. The next planned ammo box is still two clears away.'),
    45700: ('AIR SUPPORT', 'Peanuts cover balloons and helicopters while bowling balls handle most of the ground work.'),
    47000: ('CAMERA 4', 'After the lens empties, control takes roughly 390 to 450 frames to return. Extra inputs barely help.'),
    48300: ('BOTTOM FLOOR', 'The last pair starts with 32 defenders between them. Budget one more box for the final fight.'),
    49200: ('148 FRAMES', 'Watch the respawn here. This death costs about 2.47 seconds, but Leslie comes back in place.'),
    50200: ('RECOVERY', 'The last ammo stop is tied to this camera. The box won’t pay out until the lens is gone.'),
    51400: ('CAMERA 5', 'Keep the ball count low enough for the pickup. The last camera has the biggest guard group in the level.'),
    52400: ('LAST BOX', 'Thirteen balls become 37. Those extra 24 rounds cover the last fight with ammo to spare.'),
    53400: ('19 DEFENDERS', 'The final Warehouse camera starts with 19 defenders. Clear the ground first and watch for air targets.'),
    54600: ('LAST TANKS', 'Once the electric floor shuts off, the last obstacle before the elevator is one more water fight.'),
    55900: ('16 OF 16', 'This lens ends the ground route. Watch the lives jump from three to six just before flight.'),
    56800: ('FLIGHT SETUP', 'Six lives, five power and a full battery. The goal is to keep all six lives across 112 screens.'),
    57708: ('MANHATTAN', 'This split saves 43.95 seconds. Braking and better charge timing cut four flight deaths to zero.'),
    58600: ('BRAKING', 'A hit pushes the plane back about 40 pixels and kills speed. A short brake can be faster than holding full speed.'),
    59500: ('RNG  /  TRAFFIC', 'Brake earlier and the helicopter arrives at a different point in the crossing. The route tests both timings.'),
    60400: ('COIL ENTRY', 'Aim low. The metal rim at y 164 blocks the plane. The safe tunnel runs from y 170 to 176.'),
    61100: ('CHARGE TO 15', 'Hold B inside the coil at x 11,144. Leave one pip short of full to get moving sooner.'),
    61800: ('NO RESPAWNS', 'A death would send the plane back to the last coil at a standstill. A few frames of braking are cheap insurance.'),
    63000: ('BATTERY BUDGET', 'Watch the battery during the slow sections. Reaching zero stalls the plane, so the entry speed matters too.'),
    64100: ('FULL CHARGE', 'The coil at x 20,104 is worth waiting for. Fill all 16 pips before the two toughest crossings.'),
    65000: ('HIT 1   /   2', 'Watch the speed drop near x 21,334. Earlier braking here is one place to look for a faster line.'),
    65800: ('HIT 2   /   2', 'The second hit lands near x 23,890. Both hits cost speed, but neither sends the plane back to a coil.'),
    66800: ('LAST CHARGE', 'At x 25,736, leave with 12 pips. Waiting for the last four would cost time at the final coil.'),
    67550: ('SHUTDOWN SKIP', 'After the finish flag, hold A and tap START at +96 and +228 frames. Mashing START breaks the ending.'),
    68349: ('FINISH   /   19:04.27', 'START skips the score display. WRAM confirms 49,800 points and six lives. Sub-19 takes 257 more frames.'),
}

CUES = sorted(NOTES)
MASKS = ACTIONS @ (1 << np.arange(12))


def sidebar(i, stats):
    level = bisect_left(ENDS, i)
    note = NOTES[CUES[bisect_right(CUES, i)-1]]
    im = panel(level, note, i == ENDS[-1]).copy()
    cams, _, _, balls, fuel, _, _, _, digest = stats[i-1]
    digits(im, 20, 111, format_rta(i / 60).zfill(8), 56, MINT)
    digits(im, 223, 188, f'{i:05}', 25)
    start = ENDS[level-1] if level else 0
    if i < ENDS[-1]:
        digits(im, 195, 288 + level*42, format_rta((i-start)/60).zfill(8), 21, GOLD)
    if level < 3:
        count = [6,4,6][level]
        if level < 2 and i > ENDS[level]-60:
            cams = count
        left, right = f'{cams}/{count}', str(balls) if 2624 <= i and balls < 50 else '--'
    else:
        left, right = f'{fuel}/16', str(int(i >= 65417) + int(i >= 66418))
    digits(im, 22, 519, left, 34)
    digits(im, 171, 519, right, 34)
    im.paste(pad(int(MASKS[i-1])), (20, 887))
    digits(im, 160, 1061, digest[:10], 22, MINT)
    return im


def checked():
    stats = json.loads((WORK / 'stats.json').read_text())
    hashes = [s[-1] for s in stats]
    if (len(stats) != 68656 or hashes[-1] != FINAL
            or hashes != json.loads((WORK / 'check.json').read_text())):
        raise ValueError('Cold replays disagree')
    return stats


def encode(span):
    start, stop = span
    stats = checked()
    dest = WORK / f'{start:05}.mp4'
    raw = ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-r', '60', '-s']
    cmd = [
        'ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '1',
        *raw, '256x224', '-skip_initial_bytes', str(start*256*224*3),
        '-i', str(WORK / 'game.rgb'), *raw, '320x1120', '-i', 'pipe:0',
        '-filter_complex', '[0:v]scale=1280:1120:flags=neighbor,format=yuv420p[g];'
        '[1:v]format=yuv420p[s];[g][s]hstack=shortest=1',
        '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-crf', '16',
        '-video_track_timescale', '60000', str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(start+1, stop+1):
            proc.stdin.write(sidebar(i, stats).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    print(dest.name, flush=True)
    return dest


def render():
    checked()
    bounds = np.linspace(0, len(ACTIONS), 13, dtype=int).tolist()
    with ProcessPoolExecutor(12) as pool:
        parts = list(pool.map(encode, zip(bounds, bounds[1:])))
    (WORK / 'list.txt').write_text(''.join(
        f"file '{p.name}'\nduration {(b-a)/60:.9f}\n"
        for p, a, b in zip(parts, bounds, bounds[1:])
    ))


def mux():
    chapters = [';FFMETADATA1', 'title=Toys | SNES TAS | 19:04.27']
    for name, a, b in zip(NAMES, [0] + ENDS, ENDS):
        chapters += ['[CHAPTER]', 'TIMEBASE=1/60', f'START={a}', f'END={b}', f'title={name}']
    (WORK / 'chapters.txt').write_text('\n'.join(chapters) + '\n')
    video = WORK / 'toys_full.mp4'
    pcm = WORK / 'sound.pcm'
    rate = round(pcm.stat().st_size / 4 * 60 / len(ACTIONS))
    subprocess.run([
        'ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-i', str(WORK / 'list.txt'),
        '-f', 's16le', '-ac', '2', '-ar', str(rate), '-i', str(pcm),
        '-i', str(WORK / 'chapters.txt'), '-map_metadata', '2', '-map_chapters', '2',
        '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-ar', '48000',
        '-af', f'aresample=48000,apad,atrim=end_sample={len(ACTIONS)*800}',
        '-movflags', '+faststart', str(video),
    ], check=True)
    streams = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(video)
    ]))['streams']
    v, a = streams[:2]
    if ((v['width'], v['height'], int(v['nb_frames'])) != (1600,1120,len(ACTIONS))
            or any(abs(float(s['duration']) - len(ACTIONS)/60) > .01 for s in (v,a))):
        raise ValueError(streams)
    return video, rate


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def publish():
    stats = checked()
    video, rate = mux()
    tape = WORK / 'toys_full.npy'
    np.save(tape, ACTIONS)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '1142.933333', '-i', str(video),
                    '-frames:v', '1', str(WORK / 'ending.png')], check=True)
    base = 'snes/toys/recordings/tas/'
    manifest = dict(
        game='toys', title='Toys: Let the Toy Wars Begin! (SNES)', integration='Toys-Snes',
        rom_sha256=sha(next(ROMS_DIR.glob('Toys*.smc'))),
        start_contract='power_on', start_state='retro.State.NONE', intervention_class='clean',
        zero_ram_writes=True, zero_state_loads=True, maturity='M8', segments=4,
        segment_names=[n.lower() for n in NAMES], total_frames=len(ACTIONS),
        cumulative_frames=dict(zip([n.lower() for n in NAMES], ENDS)),
        duration_seconds_60fps=len(ACTIONS)/60, tape_path=base+tape.name,
        tape_sha256=hashlib.sha256(ACTIONS.tobytes()).hexdigest(), npy_sha256=sha(tape),
        verified_screenshot=base+'ending.png', final_wram_sha256=FINAL,
        final_state=dict(map_ptr='80:D344', flight_complete=14, final_score=49800, lives=6, power=5),
        verified_date='2026-12-17', independent_cold_replays_verified=2,
        matching_wram_frames=len(stats), best_video=base+video.name,
        video_bytes=video.stat().st_size, video_sha256=sha(video), video_resolution='1600x1120',
        video_fps=60, video_layout='1280x1120 gameplay + 320x1120 sidebar',
        video_frames=len(stats), video_duration_seconds=len(stats)/60, audio_rate_hz=48000,
        source_audio_rate_hz=rate, commentary_cues=len(NOTES),
        verify_command='uv run python snes/toys/scripts/verify_factory.py --full',
        render_command='uv run python snes/toys/scripts/render_tas.py',
    )
    report = WORK / 'toys_full.json'
    report.write_text(json.dumps(manifest, indent=2)+'\n')
    proof = WORK / 'toys_replay.zip'
    with ZipFile(proof, 'w', ZIP_DEFLATED) as z:
        for path in [report, tape, Path(__file__), GAME_DIR/'scripts/verify_factory.py']:
            z.write(path, path.name)
        for name in NAMES:
            path = GAME_DIR/'routes'/(name.lower()+'.txt')
            z.write(path, 'routes/'+path.name)
        z.writestr('frames.csv', 'frame,pad_mask,wram_sha256\n' + ''.join(
            f'{i},{mask},{s[-1]}\n' for i,(mask,s) in enumerate(zip(MASKS,stats),1)))
        z.writestr('README.txt', """Toys SNES | 68,656 frames at 60 fps from power-on
Use the matching ROM (SHA-256 in toys_full.json) and this repo's Toys-Snes integration.
From the retro repo root, use the headless environment in snes/toys/AGENTS.md.
Run the manifest verify_command and compare the ending and full WRAM SHA-256.
The render_command independently replays twice and compares every frame.
The bundled scripts are source copies for review. No ROM or save states are included.
frames.csv counts from 1 after each step. Masks use bits 0 to 11 in order
B Y SELECT START UP DOWN LEFT RIGHT A X L R. WRAM is the normalized 128 KiB.
The sidebar prints the first ten hex digits of the frame's SHA-256.
The replay shows reproducibility from inputs alone. Hashes do not attest to emulator integrity.
""")
    for path in (video, tape, WORK/'ending.png', report, proof):
        path.replace(OUT / path.name)


if __name__ == '__main__':
    WORK.mkdir(parents=True, exist_ok=True)
    capture(True)
    capture(False)
    render()
    publish()
    for name in ('game.rgb', 'sound.pcm', 'check.json', 'stats.json', 'list.txt', 'chapters.txt'):
        (WORK/name).unlink()
    for part in WORK.glob('[0-9][0-9][0-9][0-9][0-9].mp4'):
        part.unlink()
