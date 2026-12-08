extends Node


const STOP_TIME: float = 30
const STALL_TIME: float = 1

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

	# uncomment to draw debugging lines
	#get_tree().root.get_child(0).add_child(DebugLines.new())
	get_tree().root.get_child(0).add_child(IMAGE_EXPORTER)


func _physics_process(delta: float) -> void:
	try_reset()


func try_reset() -> void:
	print(STOP_TIMER.time_left)
	if !get_tree().root.is_node_ready():
		return
	if (!is_ball_on_screen() \
		|| floor_bounces >= 3) \
		&& STOP_TIMER.time_left > STALL_TIME:
			STOP_TIMER.stop()
			STOP_TIMER.wait_time = STALL_TIME
			STOP_TIMER.start()
	if !STOP_TIMER.is_stopped():
		return
	print("reset: { on_screen: " + str(is_ball_on_screen()) + ", bounces: " + str(floor_bounces) + " }")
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
	STOP_TIMER.wait_time = STOP_TIME
	STOP_TIMER.start()

func _on_ball_body_entered(body: Node) -> void:
	if body == GROUND:
		floor_bounces += 1
