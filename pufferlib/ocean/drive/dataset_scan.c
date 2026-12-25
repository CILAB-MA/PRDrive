#include "drive.h"

// Same actor ordering and contact geometry as the native training binding.
int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int end = atoi(argv[1]), steps = atoi(argv[2]);
    const double dt = atof(argv[3]), radius = atof(argv[4]);
    const int delta = atoi(argv[5]);
    char *file = NULL;
    size_t capacity = 0;
    while (getline(&file, &capacity, stdin) != -1) {
        file[strcspn(file, "\n")] = 0;
        Drive env = {0};
        env.control_mode = CONTROL_AGENTS;
        env.init_mode = INIT_ALL_VALID;
        env.entities = load_map_binary(file, &env);
        if (!env.entities || env.sdc_track_index >= env.num_objects) {
            fprintf(stderr, "Invalid map: %s\n", file);
            return 1;
        }
        set_active_agents(&env);
        int n = env.active_agent_count;
        printf("map,%d,", n);
        for (int k=0; k<16; k++) printf("%02x", (unsigned char)env.scenario_id[k]);
        puts("");
        for (int i=0; i<n; i++) {
            Entity *a = &env.entities[env.active_agent_indices[i]];
            int first = -1, other = -1;
            double distance = hypot(a->traj_x[0]-a->goal_position_x, a->traj_y[0]-a->goal_position_y);
            double speed = hypot(a->traj_vx[0], a->traj_vy[0]);
            const char *reason = "";
            if (!a->traj_valid[0] || !isfinite(distance) || !isfinite(speed) ||
                !isfinite(a->traj_heading[0]) || !(a->width>0 && a->length>0) ||
                !isfinite(a->width) || !isfinite(a->length) ||
                a->traj_x[0]==INVALID_POSITION || a->traj_y[0]==INVALID_POSITION ||
                a->goal_position_x==INVALID_POSITION || a->goal_position_y==INVALID_POSITION)
                reason = "invalid";
            else if (delta) {
                double dx = speed*dt, reach = radius;
                for (int t=0; t<steps; t++) {
                    double change = A_LONG_MAX*dt*dt;
                    dx = fmax(dx-change, fmin(DELTA_MAX_DX, dx+change));
                    reach += hypot(dx, DELTA_MAX_DY);
                }
                if (distance > reach + 0.05) reason = "beyond_reach";
            }
            for (int t=0; t<=end && t<a->array_size && first<0; t++) {
                if (!a->traj_valid[t]) continue;
                Entity p = *a;
                p.removed=0; p.x=a->traj_x[t]; p.y=a->traj_y[t];
                p.heading_x=cosf(a->traj_heading[t]); p.heading_y=sinf(a->traj_heading[t]);
                for (int j=0; j<env.num_actors; j++) {
                    if (i==j) continue;
                    Entity b=env.entities[j<n ? env.active_agent_indices[j] : env.static_agent_indices[j-n]];
                    if (t>=b.array_size || !b.traj_valid[t]) continue;
                    b.removed=0; b.x=b.traj_x[t]; b.y=b.traj_y[t];
                    b.heading_x=cosf(b.traj_heading[t]); b.heading_y=sinf(b.traj_heading[t]);
                    if (spawn_touching(&p,&b)) { first=t; other=b.id; break; }
                }
            }
            printf("%d,%d,%d,%d,%s\n",i,a->id,first,other,reason);
        }
        idm_free(&env);
        for (int i=0; i<env.num_entities; i++) free_entity(&env.entities[i]);
        free(env.entities); free(env.active_agent_indices); free(env.static_agent_indices);
        free(env.tracks_to_predict_indices); free(env.expert_static_agent_indices);
    }
    free(file);
    return 0;
}
