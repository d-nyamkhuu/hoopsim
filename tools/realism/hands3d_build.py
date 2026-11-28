import json, sys
tpl, data, out = sys.argv[1:4]
notes = [
    "Studio33 fingers are a fixed pose: finger curl stays at 47° and thumb at 39° from 0.1 s to takeoff. They were not motion-captured, so there is no finger movement to copy.",
    "The Studio33 hands do not fit a regulation ball: wrists stay 56-60 cm apart and the fingers never fit a 24 cm sphere (6-10 cm off), so the actor most likely had no real ball. The dashed sphere is only a loose guide. The sim keeps both palms on the ball (wrists 27 cm apart).",
    "Hand path: Studio33 pushes the hands much further out (up to 64 cm in front of the chest at 0.37 s; sim at most 32-37 cm) and raises them early, to 68 cm above the chest at 0.6 s, about 0.2 s before takeoff; then one hand drops away. The pilot is at 30 cm then, and reaches its peak of 63 cm only after takeoff (1.05 s).",
    "Hand shape: the Studio33 hand is more open, with index-to-pinky spread 46-48° vs 37-38° and a straighter thumb (37-39° curl vs about 50°).",
    "Elbows (from the sim skeleton; the render rig follows it within a few degrees): during the carry the sim folds the elbows to 110-150° with the upper arms hanging, pulling the ball to the face; Studio33 keeps the elbows at 40-95° with the upper arms raised 20-85° forward, holding the ball out.",
    "Elbows on the raise: the sim's elbows point out sideways or up (90-145° out vs 5-80° for Studio33), a 'chicken wing'. In core/skeleton.py assemble(), the elbow pole blends to 'out sideways' as the hands rise.",
    "Elbow flips: the sim's forearm swings 86° (pilot, t = 1.10) and 115° (scripted, t = 0.53) in one frame when the arm nearly straightens and the elbow pole flips.",
    "Wrist: the sim bends the wrist 50-58° toward the pinky (normal limit about 30-35°) while holding the ball; Studio33 stays within about ±14°. The sim's raw hand joint bends up to 95-120° off the forearm; the render rig only caps the total wrist angle at 55° in any direction.",
    "Hand rotation pops come from the render rig, not the sim: the rig's hand turns up to 103° in one frame while the sim's hand moves 9°.",
    "Arm proportions change mid-move: the MPFB model's upper arm is slightly shorter than its forearm (0.97); the retarget stretches only the upper arm on the raise, to 1.25, so the arm visibly grows. Sim and Studio33 are both 1.21 throughout.",
    "Sim-only problem: our finger poses jump between frames. The pilot's thumb curl swings 43°, 76°, 56°, 74° within 0.1 s around release, and the scripted run's finger curl spikes to 93° for two frames at 0.56 s. The fingers are solved independently each frame with no smoothing (rig_pose.py _pose_hands / _fit_to_ball).",
]
html = open(tpl).read().replace("__DATA__", open(data).read().replace("</", "<\\/")).replace("__NOTES__", json.dumps(notes).replace("</", "<\\/"))
open(out, "w").write(html); print("wrote", out, len(html) // 1024, "KB")
