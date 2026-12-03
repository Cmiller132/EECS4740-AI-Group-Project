extends Node


const STOP_TIME: float = 30
const OFFSCREEN_FRAMES_BEFORE_RESET: int = 30

var BALL: RigidBody2D
var NET: StaticBody2D
var GROUND: StaticBody2D
var IMAGE_EXPORTER: ImageExporter = ImageExporter.new()
var STOP_TIMER: Timer

var net_x: float
var bound_l: float
var bound_r: float
var ground_level: float

var floor_bounces: int
var offscreen_frames: int = 0


signal reset


func _ready() -> void:
	BALL = get_tree().get_nodes_in_group("ball")[0]
	NET = get_tree().get_nodes_in_group("net")[0]
	GROUND = get_tree().get_nodes_in_group("ground")[0]

	STOP_TIMER = Timer.new()
	STOP_TIMER.one_shot = true
	STOP_TIMER.wait_time = STOP_TIME

	add_child(STOP_TIMER)
	STOP_TIMER.start()

	BALL.body_entered.connect(_on_ball_body_entered)

	get_tree().root.ready.connect(_on_tree_ready)
	reset.connect(_on_reset)


func _on_tree_ready() -> void:
	net_x = NET.position.x

	var bound_offset: float = GROUND.get_bound_offset_x()

	bound_l = GROUND.position.x - bound_offset
	bound_r = GROUND.position.x + bound_offset

	ground_level = GROUND.get_ground_level()

	# Uncomment to draw debugging lines
	# get_tree().root.get_child(0).add_child(DebugLines.new())

	get_tree().root.get_child(0).add_child(IMAGE_EXPORTER)


func _physics_process(_delta: float) -> void:
	try_reset()


func try_reset() -> void:
	if !get_tree().root.is_node_ready():
		return

	var ball_on_screen: bool = is_ball_on_screen()

	# Count how many consecutive frames the ball has been off-screen.
	if ball_on_screen:
		offscreen_frames = 0
	else:
		offscreen_frames += 1

	var too_many_bounces: bool = floor_bounces > 3
	var timed_out: bool = STOP_TIMER.time_left <= 0
	var offscreen_long_enough: bool = (
		offscreen_frames >= OFFSCREEN_FRAMES_BEFORE_RESET
	)

	# Keep the current round running until one of the reset
	# conditions is actually reached.
	if !too_many_bounces && !timed_out && !offscreen_long_enough:
		return

	print(
		"reset: { on_screen: "
		+ str(ball_on_screen)
		+ ", offscreen_frames: "
		+ str(offscreen_frames)
		+ ", bounces: "
		+ str(floor_bounces)
		+ " }"
	)

	reset.emit()


func get_ball_position() -> Vector2:
	return BALL.position


func is_ball_on_screen() -> bool:
	var bb: Rect2 = BALL.get_bounding_box()
	print(bb)

	return get_viewport().get_visible_rect().encloses(bb)


func get_side_of_net(position: Vector2) -> int:
	if position.x < NET.position.x:
		return SIDE_LEFT
	else:
		return SIDE_RIGHT


func get_ball_side() -> int:
	return get_side_of_net(BALL.position)


func generate_max_speed() -> float:
	return randf_range(350.0, 500.0)


func _on_reset() -> void:
	floor_bounces = 0
	offscreen_frames = 0

	STOP_TIMER.wait_time = STOP_TIME
	STOP_TIMER.start()


func _on_ball_body_entered(_body: Node) -> void:
	floor_bounces += 1