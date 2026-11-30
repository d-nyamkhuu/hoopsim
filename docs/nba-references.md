# Three plays from NBA footage

Each opening stages the players, then uses the game's movement, ball physics, hand-contact checks and shot solver. The reference times below are approximate release times in the linked uploads. The comparison plays both views at normal speed with the shots aligned at release. The simulator uses its own players, arena, clock and camera.

| Opening | Movement in the footage | What to look for in the recreation |
| --- | --- | --- |
| `stepback_three` | Dončić attacks Gobert's front foot, retreats and gets the three off over a late contest. Release around 7.44 s. [Dallas at Minnesota, NBA](https://www.youtube.com/watch?v=Um7BqBdelcc) | The handler crosses on a low bounce, retreats facing the basket and gathers beyond the arc. The `stepback` event measures the actual outward displacement from the plant. |
| `running_bank` | James runs down the far side, takes off outside the lane and continues toward the baseline as his high runner reaches the glass. Release around 7.67 s. [Toronto at Cleveland, ESPN](https://www.youtube.com/watch?v=Rfsj8zHNfls) | The handler shortens his approach and carries horizontal momentum through the airborne part of the shot. The shot solver checks for board contact before accepting a banked make. |
| `outlet_break` | Jokić throws downcourt from the baseline. Murray is already sprinting, collects the lead pass and gathers for a jumper. Release of the jumper around 4.02 s. [Denver at San Antonio, Dunk Game](https://www.youtube.com/watch?v=7q6G6RG9IZY) | The passer leads the receiver's moving hands. The camera pans downcourt during the flight. The receiver brakes for the shot after the catch. |

## Repeat the runs

These were the settings for the first comparison. The native-frame review below uses the revised movement and the original broadcast cadences.

| Start | Seed | Duration |
| --- | ---: | ---: |
| `stepback_three` | 43 | 4.6 s |
| `running_bank` | 17 | 6.4 s |
| `outlet_break` | 17 | 4.1 s |

```bash
python -m hoopsim generate --out out/outlet --start outlet_break --seed 17 --duration 4.1 \
  --court nba --defense man --env arena --camera broadcast_main --pace 1 --fps 24 \
  --renderer cycles --quality preview --width 640 --height 360 --samples 3 --motion-blur 0 --video-only
```

## Measurements from the first comparison

The controlled comparisons use the same starting positions and seeds, substituting the previous movement or passing behavior one at a time. These are simulator measurements. The broadcasts provided visual references.

| Measurement | Previous behavior | Updated behavior |
| --- | ---: | ---: |
| Step-back retreat before gathering | No retreat | 1.29 m |
| Largest change from initial horizontal velocity while airborne on the runner | 0.63 m/s | 0.00 m/s |
| Speed of the outlet receiver at the catch | 0.10 m/s | 6.29 m/s |
| Elapsed time from outlet release to catch | 2.90 s | 1.29 s |
| Horizontal position of the outlet catch in the broadcast frame, measured from the left | 98% | 73% |

The updated outlet covers 21.93 m horizontally. Its catch and the bank shot's board contact both appear in the emitted events. Run `python -m unittest tests/test_realism.py` to check the three openings, including the defensive contest, airborne velocity, catch speed and broadcast framing.

## Native-frame motion review

The second pass covers the scoring action in each broadcast. The local review viewer (`tools/review_nba_frames.py`) displays every consecutive source frame alongside a separately simulated and rendered frame at the same cadence, plus the nearest frame from the previous 24 fps recreation. Each pair shares an approximate shot-release anchor so differences before and after release remain visible at their original speed.

| Play | Source release frame (zero-based) | Updated render | Observed discrepancy and result |
| --- | ---: | --- | --- |
| Dončić | 223 at 7.441 s | Seed 43, 4.45 s, 30000/1001 fps | He leans away after release with one shoe ahead of the other. The previous shooter jumped vertically. The updated shooter pushes off backward, continues to face the basket and recovers through the landing. Horizontal airborne travel is 0.74 m. |
| James | 230 at 7.674 s | Seed 17, 6.42 s, 30000/1001 fps | James runs down the far side and shoots from outside the paint. The previous handler turned toward the middle and released 2.20 m from the court’s centreline, just inside the lane. The revised runner releases 4.66 m from the centreline. The shot solver aims through a reflected rim position and verifies glass contact before the make. |
| Murray | 241 at 4.021 s | Seed 17, 4.08 s, 60000/1001 fps | The receiver meets the ball at 1.84 m while travelling at 6.27 m/s, brings it down to 1.10 m and brakes into the jumper. Catch to release now takes 1.12 s, up from 0.82 s in the preceding native-rate render. First hand contact is visible around source frames 173–175 and release around 240–241, an interval of roughly 1.08–1.13 s. |

The alignment uses decoded presentation times and the observed release in each broadcast. Motion blur and intervening defenders make release timing uncertain by a few source frames. The possessions use the simulator's players and cameras. Play clocks, exact placements of the other nine players and individual joint trajectories will differ.

The fadeaway also exposed a landing error. When the gait resumed at its pre-jump phase, one ankle travelled 0.75 m horizontally between the last airborne frame and the first grounded frame of the initial fadeaway. Restarting the swing from the landing position reduced that to 0.055 m at the same 29.97 fps. In the runner, the paint corners locate the shooter outside the lane even while the camera pans.

On the step-back, we measured the shoulder-midpoint to hip-midpoint line against image vertical in the broadcast and projected the same joints through the simulated camera (using [Xenova/yolov8n-pose](https://huggingface.co/Xenova/yolov8n-pose)). Across source frames 223–242, the mean absolute difference was 14.8° with the original vertical jumper, 6.2° with the first fadeaway and 1.3° after delaying the deeper lean until descent. At frame 227 the broadcast measured 10.2°, the first fadeaway 21.5° and the revised one 11.9°. Through the next recovery step (frames 243–259), the error fell from 12.9° to 1.7°. All four broadcast landmarks had model confidence above 0.90 in both windows. The cameras differ, so the comparison measures the visible silhouette.

### Game implementations reviewed

* Vibe Basketball eases the displacement of each part of a move separately. We used that idea for the fadeaway. Its modest release lean and deeper landing lean have distinct timing, so the arms can finish the shot while the torso is still balancing. [MIT-licensed player controller](https://github.com/mike007jd/vibebasketball/blob/184a5b27ee259869744f0b32de9954ab7983c1bb/src/entities/player.js#L739-L784)
* Double Dribble Web treats shot preparation and release as separate events. Our running outlet catch now has its own recovery before shot preparation starts. The arms meet the incoming pass on its existing contact beat, then follow the ball as the receiver brakes. [MIT-licensed shot controller](https://github.com/wieslawsoltes/DoubleDribbleWeb/blob/08880f524f9c5c822f8d8433072503fe7379ef2c/src/core/game.js#L383-L402)
* The original NBA Jam source archive has a distinct fadeaway sequence that saves and restores velocity around the jump. We used the archive as a historical gameplay reference. [NBA Jam animation sequences](https://github.com/historicalsource/nba-jam/blob/main/PLYRSEQ.ASM#L1193)

### Rebuild the review

Use the render command above for each opening with the duration and frame rate in the native-frame table. Pass the rate as a decimal, `29.97002997002997` or `59.94005994005994`, use two Cycles samples and put each result in `out/_dev/nba_reference/frame_study/native/<start>`. With locally saved source excerpts and previous renders in their original directories, run:

```bash
python tools/review_nba_frames.py out/_dev/nba_reference
```

Open `frame_study/review/index.html` under that output directory. Each play includes a CSV mapping the broadcast frame and timestamp to both simulator frames. The shooter-centred magnifiers use image coordinates only. Use the wide camera view to see how the feet move relative to the court.

## Defenders and off-ball players

The off-ball review follows two roles per possession through 185 consecutive broadcast frames across the three plays (`tools/review_offball_frames.py`). The middle and right columns show the preceding and revised native-rate simulations, aligned separately to the observed release. Each crop follows its subject, and floor lines show when a foot stays in place as the body moves.

| Broadcast window | What the footage shows | What changed in the simulation |
| --- | --- | --- |
| Dončić, 182–238 at 29.97 fps | Gobert follows the drive, plants wide, then pushes back toward the shooter with a hand up. The near-side Dallas spacer stays available through the gather. | The defender closes to 1.28 m at release, down from 1.66 m. The perimeter teammate previously travelled 1.03 m during the gather. He now holds his spot and can move on release. |
| James, 190–246 at 29.97 fps | Toronto's red #7 checks his retreat and turns toward the drive. The off-ball Cleveland runner continues into the lane. | The helper previously travelled away from the shooter at 2.36 m/s at release. He now moves toward him at 1.65 m/s. The track of the off-ball runner still covers 2.56 m during the gather, with a peak turn rate of 260°/s across the window, down from 401°/s. |
| Murray, 173–243 at 59.94 fps | Spurs #31 chases into a one-foot contest with his free knee up. Behind him, #24 follows the inside lane and shortens his stride. | The chaser's airborne travel increases from 0.75 m to 1.55 m. His closest horizontal center-to-center distance from the shooter while airborne increases from 0.56 m to 1.11 m. The trailing attacker brakes from a previous 5.61 m/s at release to 1.31 m/s, giving the weak-side defender room to check his stride. |

For a source plant, step through Toronto frames 206–216. After compensating for the camera pan using floor features, #7's left ankle stays near horizontal pixel 833 at frames 206 and 208. It moves to 858 by frame 214 as he redirects. The frame maps include source ankle coordinates in the first frame's image plane. Blank cells indicate low pose confidence (below 0.80), an obscured foot or an ambiguous identity in traffic. The score graphic hides the Dallas spacer's shoes. His position and timing are visible from his torso and nearby court markings.

Simulator metrics use positions in court meters. Velocity toward the shooter is the defender's velocity projected onto the line between the players. The contact-travel columns measure horizontal displacement of the slower grounded heel or toe between adjacent frames, requiring the contact point to stay within 4 mm of its first-percentile height in that clip. The broadcast crops support comparisons of timing and direction. Their perspective and occlusions limit reconstruction of joint angles and exact floor contact.

With locally saved source excerpts, reference tracks and the two sets of rendered frames, rebuild the viewer and movie with `python tools/review_offball_frames.py out/_dev/nba_reference`. The updated runs in `offball_study/native` contain the frames in the reviewed windows.

## Hand contact and player collisions

Close-up contact studies use the same animated bodies and ball as the broadcast render. On the crossover, the receiving hand moves into position during the rebound; in the side view of the jumper, the shooting hand moves beneath the ball at the set point while the guide hand peels away and the ball rolls off the index and middle fingers.

| Simulated moment (zero-based frame) | Before | After |
| --- | --- | --- |
| Step-back crossover, 29 | The closest hand was 262 mm from the ball surface. | The receiving hand was 1 mm from the surface. |
| Running dribble, 60 and 71 | The hand penetrated the ball by 34 mm on one return and missed by 120 mm on the next. | The gap rounded to 1 mm on both returns. |
| Outlet pass, 28, and catch, 105 | Both hands penetrated the ball by 6–7 mm before the pass. One hand penetrated 3 mm on the catch. | Both hands were within about 1 mm of the surface in both frames. |
| Outlet jumper, 171 (last held frame) | The shooting hand penetrated 3 mm and the guide was 7 mm away. | The shooting index and middle fingers were each about 1 mm from the ball. The thumb was 15 mm away and the guide was 130 mm away. |

The distances above are from Blender's deformed hand triangles to the ball surface. The collision scan tested all ten player body meshes at every exported frame. Each intersecting pair counts once per frame. Counts went from 23 to 0 in the step-back (133 frames), from 121 to 0 in the running bank (192 frames), and from 23 to 0 in the outlet (245 frames). In outlet frame 173 the trailing attacker's left fingers previously crossed the weak-side defender's right thigh. Their centers are now 1.27 m apart, up from 0.75 m. These checks cover skin geometry at the three clips' native frame rates.

### Catch, shooting pocket and support foot

In the outlet, the high catch now travels with the runner. The wrists yield along the incoming pass velocity and the elbows lower as the ball comes into the chest. In frames 103–121, the right arm previously intersected the head on six frames. The updated mesh check found zero, with at least 89 mm between the ball and the head, hair or headband.

In the step-back, the two-hand gather moves forward and toward the shooting shoulder before the wrist turns beneath the ball. Over the sampled lift and release (frames 57–77), the ball now clears the head, hair and headband by at least 88 mm. The two hand meshes stay separate through the follow-through.

In the running dribble, one shoe now stays within 5 mm of the floor in all 51 sampled frames (45–95), up from 36 frames in the previous render. The crossover shifts the pelvis and turns the shoulders as the receiving hand moves into its own lane. The jersey and shorts hems also lag the pelvis on a foot strike or change of direction, using animated garment shapes.
