extends RigidBody2D


var START_POS: Vector2

@onready var col: CollisionShape2D = $CollisionShape2D
@onready var shape: CircleShape2D = col.shape


func _ready() -> void:
	START_POS = position
	GameData.reset.connect(reset)
	reset()


func get_bounding_box() -> Rect2:
	var ret: Rect2
	ret.size = Vector2(
		scale.x*col.scale.x*shape.radius*2,
		scale.y*col.scale.y*shape.radius*2)
	ret.position = position - ret.size/2
	return ret


func reset() -> void:
	var new_transform: Transform2D = get_transform()
	new_transform.origin = _get_random_start_pos()
	PhysicsServer2D.body_set_state(self, PhysicsServer2D.BODY_STATE_TRANSFORM, new_transform)
	PhysicsServer2D.body_set_state(self, PhysicsServer2D.BODY_STATE_LINEAR_VELOCITY, Vector2.ZERO)


func _get_random_start_pos() -> Vector2:
	var start: Vector2 = START_POS
	if randi_range(0, 1) == 1:
		var center: float = get_viewport().get_visible_rect().size.x/2
		start.x = 2*center - start.x
	return start
