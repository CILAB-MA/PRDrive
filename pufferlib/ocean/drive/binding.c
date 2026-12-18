#include <Python.h>
#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_COHORT_LOG
static void cohort_log(PyObject *, Drive **, int);
#define MY_PUT
#include "../env_binding.h"

static int my_put(Env *env, PyObject *args, PyObject *kwargs) {
    PyObject *obs = PyDict_GetItemString(kwargs, "observations");
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return 1;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return 1;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyDict_GetItemString(kwargs, "actions");
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return 1;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return 1;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return 1;
    }

    PyObject *rew = PyDict_GetItemString(kwargs, "rewards");
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return 1;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return 1;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyDict_GetItemString(kwargs, "terminals");
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return 1;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return 1;
    }
    env->terminals = PyArray_DATA(terminals);
    return 0;
}

static unsigned int excluded_mask(PyObject *kwargs, int map_id) {
    PyObject *masks = PyDict_GetItemString(kwargs, "excluded_masks");
    if (!masks || !PyDict_Check(masks)) return 0;
    PyObject *key = PyLong_FromLong(map_id);
    PyObject *value = PyDict_GetItem(masks, key);
    Py_DECREF(key);
    return value ? (unsigned int)PyLong_AsUnsignedLongMask(value) : 0;
}

static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs) {
    // This function samples maps until we have enough agents to fill the batch.
    // It returns a tuple of (agent_offsets, map_ids, env_count).
    char *map_dir = unpack_str(kwargs, "map_dir");
    int num_agents = unpack(kwargs, "num_agents");
    int num_maps = unpack(kwargs, "num_maps");
    int init_mode = unpack(kwargs, "init_mode");
    int control_mode = unpack(kwargs, "control_mode");
    int sdc_controller = unpack(kwargs, "sdc_controller");
    int non_sdc_controller = unpack(kwargs, "non_sdc_controller");
    int non_vehicle_controller = unpack(kwargs, "non_vehicle_controller");
    int init_steps = unpack(kwargs, "init_steps");
    int goal_behavior = unpack(kwargs, "goal_behavior");
    float goal_target_distance = unpack(kwargs, "goal_target_distance");
    int max_controlled_agents = unpack(kwargs, "max_controlled_agents");

    // Deterministic map sampling
    int seed = unpack(kwargs, "seed");
    srand(seed);

    // Optional: a Python-provided, priority-ordered list of candidate map ids
    // (e.g. from a PLR LevelSampler). When present, this loop consumes ids
    // from it instead of calling rand() -- Python decides *which* maps are
    // worth trying, C still decides *how many* it takes to fill the agent
    // budget, since that count depends on how many controllable agents each
    // map happens to contain.
    PyObject *map_id_queue_obj = PyDict_GetItemString(kwargs, "map_id_queue");
    int32_t *map_id_queue = NULL;
    Py_ssize_t map_id_queue_len = 0;
    if (map_id_queue_obj && map_id_queue_obj != Py_None) {
        if (!PyObject_TypeCheck(map_id_queue_obj, &PyArray_Type)) {
            PyErr_SetString(PyExc_TypeError, "map_id_queue must be a NumPy array");
            return NULL;
        }
        PyArrayObject *queue_arr = (PyArrayObject *)map_id_queue_obj;
        if (!PyArray_ISCONTIGUOUS(queue_arr) || PyArray_TYPE(queue_arr) != NPY_INT32) {
            PyErr_SetString(PyExc_ValueError, "map_id_queue must be a contiguous int32 NumPy array");
            return NULL;
        }
        map_id_queue = (int32_t *)PyArray_DATA(queue_arr);
        map_id_queue_len = PyArray_SIZE(queue_arr);
    }
    int map_id_queue_pos = 0;
    int map_id_queue_exhausted_warned = 0;

    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = num_agents;
    int maps_checked = 0;

    PyObject *agent_offsets = PyList_New(max_envs + 1);
    PyObject *map_ids = PyList_New(max_envs);

    // printf("map_dir: %s, num_maps: %d\n", map_dir, num_maps);

    // Getting env count
    while (total_agent_count < num_agents && env_count < max_envs) {
        char map_file[512];

        // printf("Sampling map for env %d (total agents so far: %d)\n", env_count, total_agent_count);
        // Take the next candidate from Python's priority queue if one was
        // provided, otherwise sample randomly with replacement (unchanged).
        int map_id;
        if (map_id_queue != NULL) {
            if (map_id_queue_pos < map_id_queue_len) {
                map_id = (int)map_id_queue[map_id_queue_pos++];
            } else {
                // Queue ran out before the agent budget was met -- fall back
                // to random rather than hang. Should be rare if the caller
                // sizes the batch generously (see LevelSampler.sample_batch).
                if (!map_id_queue_exhausted_warned) {
                    printf("WARNING: map_id_queue exhausted after %d entries; falling back to random "
                           "sampling for the rest of this batch\n",
                           (int)map_id_queue_len);
                    map_id_queue_exhausted_warned = 1;
                }
                map_id = rand() % num_maps;
            }
        } else {
            map_id = rand() % num_maps;
        }

        // printf("Sampling map_id: %d\n", map_id);

        Drive *env = calloc(1, sizeof(Drive));
        env->init_mode = init_mode;
        env->control_mode = control_mode;
        env->sdc_controller = sdc_controller;
        env->non_sdc_controller = non_sdc_controller;
        env->non_vehicle_controller = non_vehicle_controller;
        env->init_steps = init_steps;
        if (PyDict_GetItemString(kwargs, "early_steps"))
            env->early_steps = unpack(kwargs, "early_steps");
        env->goal_behavior = goal_behavior;
        env->goal_target_distance = goal_target_distance;
        env->max_controlled_agents = max_controlled_agents;
        snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
        env->entities = load_map_binary(map_file, env);

        // Count the number of controllable agents in map
        env->check_reachability = PyDict_GetItemString(kwargs, "check_reachability") == Py_True;
        env->excluded_slots = excluded_mask(kwargs, map_id);
        set_active_agents(env);

        // Skip map if it doesn't contain any controllable agents
        if (env->active_agent_count == 0) {
            maps_checked++;

            // Safeguard: if we've checked all available maps and found no active agents, raise an error
            if (maps_checked >= num_maps) {
                for (int j = 0; j < env->num_entities; j++) {
                    free_entity(&env->entities[j]);
                }
                free(env->entities);
                free(env->active_agent_indices);
                free(env->static_agent_indices);
                free(env->expert_static_agent_indices);
                free(env->tracks_to_predict_indices);
                free(env);
                Py_DECREF(agent_offsets);
                Py_DECREF(map_ids);
                char error_msg[256];
                sprintf(error_msg, "No controllable agents found in any of the %d available maps", num_maps);
                PyErr_SetString(PyExc_ValueError, error_msg);
                return NULL;
            }

            for (int j = 0; j < env->num_entities; j++) {
                free_entity(&env->entities[j]);
            }
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env->tracks_to_predict_indices);
            free(env);
            continue;
        }

        // Store map_id
        PyObject *map_id_obj = PyLong_FromLong(map_id);
        PyList_SetItem(map_ids, env_count, map_id_obj);
        // Store agent offset
        PyObject *offset = PyLong_FromLong(total_agent_count);
        PyList_SetItem(agent_offsets, env_count, offset);
        total_agent_count += env->active_agent_count;
        env_count++;
        for (int j = 0; j < env->num_entities; j++) {
            free_entity(&env->entities[j]);
        }
        free(env->entities);
        free(env->active_agent_indices);
        free(env->static_agent_indices);
        free(env->tracks_to_predict_indices);
        free(env->expert_static_agent_indices);
        free(env);
    }

    if (total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }

    PyObject *final_total_agent_count = PyLong_FromLong(total_agent_count);
    PyList_SetItem(agent_offsets, env_count, final_total_agent_count);
    PyObject *final_env_count = PyLong_FromLong(env_count);

    // resize lists
    PyObject *resized_agent_offsets = PyList_GetSlice(agent_offsets, 0, env_count + 1);
    PyObject *resized_map_ids = PyList_GetSlice(map_ids, 0, env_count);
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SetItem(tuple, 0, resized_agent_offsets);
    PyTuple_SetItem(tuple, 1, resized_map_ids);
    PyTuple_SetItem(tuple, 2, final_env_count);
    return tuple;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->ini_file = unpack_str(kwargs, "ini_file");
    env_init_config conf = {0};
    if (ini_parse(env->ini_file, handler, &conf) < 0) {
        printf("Error while loading %s", env->ini_file);
    }
    if (kwargs && PyDict_GetItemString(kwargs, "episode_length")) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (conf.episode_length <= 0) {
        PyErr_SetString(PyExc_ValueError, "episode_length must be > 0 (set in INI or kwargs)");
        return -1;
    }

    // async_resets: default to 1 (training behavior), set 0 for eval
    env->async_resets = conf.async_resets;
    if (kwargs && PyDict_GetItemString(kwargs, "async_resets")) {
        env->async_resets = (int)unpack(kwargs, "async_resets");
    }
// Allow all settings to be overridden via kwargs (ini provides defaults)
#define OVERRIDE_INT(field)                                                                                            \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (int)unpack(kwargs, #field);                                                                      \
    }
#define OVERRIDE_FLOAT(field)                                                                                          \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (float)unpack(kwargs, #field);                                                                    \
    }

    OVERRIDE_INT(render_mode);
    OVERRIDE_INT(action_type);
    OVERRIDE_INT(dynamics_model);
    OVERRIDE_FLOAT(reward_vehicle_collision);
    OVERRIDE_FLOAT(reward_offroad_collision);
    OVERRIDE_FLOAT(obs_partner_noise_speed);
    OVERRIDE_FLOAT(obs_partner_noise_pos);
    OVERRIDE_FLOAT(reward_goal);
    OVERRIDE_FLOAT(reward_goal_progress);
    OVERRIDE_INT(collision_behavior);
    OVERRIDE_INT(offroad_behavior);
    OVERRIDE_FLOAT(dt);
    OVERRIDE_INT(termination_mode);
    OVERRIDE_INT(init_mode);
    OVERRIDE_INT(control_mode);
    OVERRIDE_INT(goal_behavior);
    OVERRIDE_FLOAT(goal_target_distance);
    OVERRIDE_FLOAT(goal_radius);
    OVERRIDE_FLOAT(goal_speed);
    OVERRIDE_INT(max_controlled_agents);
    OVERRIDE_INT(fix_rewards);
    OVERRIDE_INT(fix_lambdas);
    OVERRIDE_FLOAT(lambda_value);
    OVERRIDE_INT(async_resets);

#undef OVERRIDE_INT
#undef OVERRIDE_FLOAT

    env->action_type = conf.action_type;
    env->dynamics_model = conf.dynamics_model;
    env->reward_vehicle_collision = conf.reward_vehicle_collision;
    env->reward_offroad_collision = conf.reward_offroad_collision;
    env->obs_partner_noise_speed = conf.obs_partner_noise_speed;
    env->obs_partner_noise_pos = conf.obs_partner_noise_pos;
    env->reward_goal = conf.reward_goal;
    env->reward_goal_progress = conf.reward_goal_progress;
    env->fix_rewards = conf.fix_rewards;
    env->fix_lambdas = conf.fix_lambdas;
    env->lambda_value = conf.lambda_value;
    env->episode_length = conf.episode_length;
    env->termination_mode = conf.termination_mode;
    env->collision_behavior = conf.collision_behavior;
    env->offroad_behavior = conf.offroad_behavior;
    env->max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    env->dt = conf.dt;
    env->init_mode = (int)unpack(kwargs, "init_mode");
    env->control_mode = (int)unpack(kwargs, "control_mode");
    env->sdc_controller = (int)unpack(kwargs, "sdc_controller");
    env->non_sdc_controller = (int)unpack(kwargs, "non_sdc_controller");
    env->non_vehicle_controller = (int)unpack(kwargs, "non_vehicle_controller");
    env->goal_behavior = (int)unpack(kwargs, "goal_behavior");
    env->goal_target_distance = (float)unpack(kwargs, "goal_target_distance");
    env->goal_radius = (float)unpack(kwargs, "goal_radius");
    env->goal_speed = (float)unpack(kwargs, "goal_speed");
    env->render_mode = (int)unpack(kwargs, "render_mode");
    char *map_dir = unpack_str(kwargs, "map_dir");
    int map_id = unpack(kwargs, "map_id");
    int max_agents = unpack(kwargs, "max_agents");
    int init_steps = unpack(kwargs, "init_steps");
    char map_file[512];
    snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
    env->num_agents = max_agents;
    env->map_name = strdup(map_file);
    env->init_steps = init_steps;
    if (PyDict_GetItemString(kwargs, "early_steps"))
        env->early_steps = unpack(kwargs, "early_steps");
    env->timestep = init_steps;
    env->async_resets = conf.async_resets;
    env->her_ego_xy = NULL;
    env->her_ego_heading = NULL;
    env->her_goal_xy = NULL;
    // Optional HER side-channels: contiguous float32 arrays of shape (max_agents, 2)
    // passed as kwargs. Missing/None keeps pointers NULL (HER disabled for this env).
    {
        const char *her_keys[] = {"her_ego_xy", "her_ego_heading", "her_goal_xy"};
        float **her_ptrs[] = {&env->her_ego_xy, &env->her_ego_heading, &env->her_goal_xy};
        for (int hi = 0; hi < 3; hi++) {
            PyObject *arr_obj = kwargs ? PyDict_GetItemString(kwargs, her_keys[hi]) : NULL;
            if (!arr_obj || arr_obj == Py_None) {
                continue;
            }
            if (!PyObject_TypeCheck(arr_obj, &PyArray_Type)) {
                PyErr_Format(PyExc_TypeError, "%s must be a NumPy array", her_keys[hi]);
                return -1;
            }
            PyArrayObject *arr = (PyArrayObject *)arr_obj;
            if (!PyArray_ISCONTIGUOUS(arr) || PyArray_TYPE(arr) != NPY_FLOAT32) {
                PyErr_Format(PyExc_ValueError, "%s must be contiguous float32", her_keys[hi]);
                return -1;
            }
            if (PyArray_NDIM(arr) != 2 || PyArray_DIM(arr, 1) != 2) {
                PyErr_Format(PyExc_ValueError, "%s must have shape (N, 2)", her_keys[hi]);
                return -1;
            }
            if (PyArray_DIM(arr, 0) < max_agents) {
                PyErr_Format(PyExc_ValueError, "%s first dim must be >= max_agents", her_keys[hi]);
                return -1;
            }
            *her_ptrs[hi] = (float *)PyArray_DATA(arr);
        }
    }
    if (PyDict_GetItemString(kwargs, "reward_route_progress"))
        env->reward_route_progress = unpack(kwargs, "reward_route_progress");
    env->excluded_slots = excluded_mask(kwargs, map_id);
    env->check_reachability = PyDict_GetItemString(kwargs, "check_reachability") == Py_True;
    init(env);
    PyObject *slots = PyDict_GetItemString(kwargs, "original_slots");
    PyObject *failed = PyDict_GetItemString(kwargs, "failed_slots");
    if (slots && PyList_Check(slots) && failed && PySet_Check(failed)) {
        for (int i = 0; i < env->active_agent_count; i++) {
            PyObject *slot = PyLong_FromLong(env->original_slot[i]);
            env->failed_slot[i] = PySet_Contains(failed, slot) == 1;
            PyList_Append(slots, slot);
            Py_DECREF(slot);
        }
    }
    return 0;
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "initial_overlap_at_goal_rate", log->initial_overlap_at_goal_rate);
    assign_to_dict(dict, "initial_overlap_rate", log->initial_overlap_rate);
    assign_to_dict(dict, "initial_overlap_worsened_rate", log->initial_overlap_worsened_rate);
    assign_to_dict(dict, "initial_overlap_unresolved_rate", log->initial_overlap_unresolved_rate);
    assign_to_dict(dict, "initial_overlap_peak_increase_m", log->initial_overlap_peak_increase_m);
    assign_to_dict(dict, "at_fault_collision_rate", log->at_fault_collision_rate);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "offroad_per_agent", log->offroad_per_agent);
    assign_to_dict(dict, "collisions_per_agent", log->collisions_per_agent);
    assign_to_dict(dict, "perc_controlled", log->perc_controlled);
    assign_to_dict(dict, "route_progress", log->route_progress);
    assign_to_dict(dict, "lateral_error_avg", log->lateral_error_avg);
    assign_to_dict(dict, "rear_collision_rate", log->rear_collision_rate);
    assign_to_dict(dict, "longitudinal_error_avg", log->longitudinal_error_avg);
    assign_to_dict(dict, "displacement_error_avg", log->displacement_error_avg);
    assign_to_dict(dict, "delta_v_sum", log->delta_v_sum);
    assign_to_dict(dict, "delta_v_max", log->delta_v_max);
    assign_to_dict(dict, "delta_v_count", log->delta_v_count);
    assign_to_dict(dict, "delta_v_under_1mph", log->delta_v_under_1mph);
    //   assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    //  assign_to_dict(dict, "perc_other", log->perc_other);
    //  assign_to_dict(dict, "goals_sampled_this_episode", log->goals_sampled_this_episode);
    //  assign_to_dict(dict, "goals_reached_this_episode", log->goals_reached_this_episode);
    //  assign_to_dict(dict, "speed_at_goal", log->speed_at_goal);
    //   assign_to_dict(dict, "avg_displacement_error", log->avg_displacement_error);
    return 0;
}

static void cohort_log(PyObject *dict, Drive **envs, int count) {
    Log total = {0};
    int fields = sizeof(Log) / sizeof(float);
    for (int i = 0; i < count; i++) {
        Log *src = &envs[i]->failed_log;
        for (int j = 0; j < fields; j++)
            ((float *)&total)[j] += ((float *)src)[j];
        *src = (Log){0};
    }
    float n = total.n;
    if (!n) return;
    for (int j = 0; j < fields; j++) ((float *)&total)[j] /= n;
    total.n = n;
    if (total.goals_sampled_this_episode)
        total.completion_rate = total.goals_reached_this_episode / total.goals_sampled_this_episode;
    PyObject *metrics = PyDict_New();
    my_log(metrics, &total);
    PyObject *key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(metrics, &pos, &key, &value)) {
        PyObject *name = PyUnicode_FromFormat("failed/%U", key);
        PyDict_SetItem(dict, name, value);
        Py_DECREF(name);
    }
    Py_DECREF(metrics);
}
