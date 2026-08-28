import subprocess

items = [
    # {
    # "image": "physic",
    # "caption": "A ball rolls down the ramp, strikes the box and pushes it along the ground before both stop."
    # },
    # {
    #     "image": "physic2",
    #     "caption": "A ball rolls on a skateboard as they move downhill, then falls off the skateboard as it accelerates down the slope."
    # },
    # {
    #     "image": "physic3",
    #     "caption": "A ball rests on a cart as the cart moves forward, causing the ball to fall off due to inertia."
    # },
    # {
    #     "image": "physic4",
    #     "caption": "A person throws a ball against a wall. The ball bounces off the wall and falls back to the ground."
    # },
    # {
    #     "image": "physic5",
    #     "caption": "A ball falls from above, lands on the ground and bounces beside the two resting balls."
    # },
    {
        "image": "image1",
        "caption": "A block slides down the inclined plane, pulling the ball upward through the pulley."
    },
    {
        "image": "image2",
        "caption": "A black block moves downward, pulling the smaller block upward through a pulley system."
    },
    {
        "image": "image3",
        "caption": "Two balls roll down opposite slopes, collide, and bounce away from each other in opposite directions."
    },
    {
        "image": "image4",
        "caption": "A rocket launches upward from the launch pad, rising rapidly into the sky."
    },
    {
        "image": "image5",
        "caption": "A car moves forward while a pendulum hanging from the roof swings along with the motion of the vehicle."
    },
    {
        "image": "image6",
        "caption": "A hand pushes the first of six dominoes, causing them to begin falling one after another."
    },
    {
        "image": "image7",
        "caption": "A pendulum attached to the ceiling swings back and forth."
    },
    {
        "image": "image8",
        "caption": "A block is pulled downward, stretching the spring attached to the ceiling."
    },
    {
        "image": "image9",
        "caption": "Two carts move toward each other and collide, bouncing apart after the impact."
    },
    {
        "image": "image10",
        "caption": "A ball rolls along the edge of a table, about to fall to the ground."
    },
    {
        "image": "image11",
        "caption": "Four balls fall to the ground, bounce upward, and continue bouncing with smaller rebounds until they gradually come to rest."
    },
    {
        "image": "image12",
        "caption": "A cannon fires a projectile."
    },
    {
        "image": "image13",
        "caption": "A pendulum attached to the ceiling swings back and forth, with a nail blocking its path."
    },
    {
        "image": "image14",
        "caption": "A ball rolls down the curved track at high speed, follows the ramp through the curve, then leaves the ramp and follows a ballistic arc through the air."
    },
    {
        "image": "image15",
        "caption": "A ball rolls along the ground and climbs halfway up the steep curved ramp, loses momentum, then falls back down."
    },
]

for item in items:
    cmd = [
        "python",
        "-m", "pgmpo.pipeline",
        "--sketch", item["image"],
        # "--use_mock",
        "--caption", item["caption"],
        "--num_frames", "40",
        "--stop_after", "9",
    ]

    print("=" * 80)
    print(f"Running: {item['image']}")
    print(f"Caption: {item['caption']}")
    print("=" * 80)

    result = subprocess.run(cmd)

    if result.returncode != 0:
        print(f"[ERROR] {item['image']} failed with return code {result.returncode}")
        break

print("Done.")