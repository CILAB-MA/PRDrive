// Offline Drive scan. Match Drive's original-slot ordering and early-contact pruning.
#include "drive.h"

static int blocks(Entity *b, Entity *a) {
    if (b->type != VEHICLE) return 0;
    int frames = b->controller == CONTROLLER_STATIC ? 1 : 109;
    if (frames > b->array_size) return 0;
    bool covers = true, nearby = true;
    for (int t=0;t<frames;t++) {
        if (!b->traj_valid[t] || b->traj_x[t]==INVALID_POSITION) return 0;
        double x=a->goal_position_x-b->traj_x[t], y=a->goal_position_y-b->traj_y[t];
        double c=cos(b->traj_heading[t]), s=sin(b->traj_heading[t]);
        covers &= fabs(x*c+y*s)<=b->length/2 && fabs(y*c-x*s)<=b->width/2;
        nearby &= x*x+y*y<=6.25;
        if (!covers && !nearby) return 0;
    }
    return covers ? 1 : nearby ? 2 : 0;
}
int main(int argc,char **argv) {
    if(argc!=4) return 2;
    for (int m=atoi(argv[2]);m<atoi(argv[3]);m++) {
        char file[512];
        snprintf(file,sizeof file,"%s/map_%03d.bin",argv[1],m);
        Drive d={0};
        d.control_mode=CONTROL_AGENTS; d.init_mode=INIT_ALL_VALID;
        d.sdc_controller=d.non_sdc_controller=d.non_vehicle_controller=CONTROLLER_POLICY;
        d.early_steps=6; d.check_reachability=true;
        d.entities=load_map_binary(file,&d);
        if(!d.entities) return 3;
        // Collect counts before filtering for the shared dataset index.
        Drive raw=d;
        raw.early_steps=0;
        raw.check_reachability=false;
        set_active_agents(&raw);
        unsigned invalid=0, active=0;
        for(int i=0;i<raw.active_agent_count;i++){
            if(unreachable_10k(&raw.entities[raw.active_agent_indices[i]])) invalid |= 1u<<i;
        }
        free(raw.active_agent_indices);
        free(raw.static_agent_indices);
        free(raw.expert_static_agent_indices);
        set_active_agents(&d);
        for(int i=0;i<d.active_agent_count;i++) active |= 1u<<d.original_slot[i];
        printf("M,%d,%d,%u,%u\n",m,raw.active_agent_count,invalid,active);
        for(int i=0;i<d.active_agent_count;i++){
            Entity *a=&d.entities[d.active_agent_indices[i]];
            for(int j=0;j<d.static_agent_count;j++){
                Entity *b=&d.entities[d.static_agent_indices[j]];
                int why=blocks(b,a);
                if(why){
                    printf("%d,%d,%d,%d,%d\n",m,d.original_slot[i],a->id,b->id,why);
                    break;
                }
            }
        }
        for(int i=0;i<d.num_entities;i++) free_entity(&d.entities[i]);
        free(d.entities); free(d.active_agent_indices); free(d.static_agent_indices);
        free(d.expert_static_agent_indices); free(d.tracks_to_predict_indices);
        idm_free(&d);
    }
    return 0;
}
