// Feeds one attack at a time to Emerald's own damage code and prints the damage.
// build.h and code.h are cut from a pokeemerald checkout by damage.py and are never committed.
#include <stdio.h>
#include "build.h"

struct BattlePokemon gBattleMons[MAX_BATTLERS_COUNT];
struct BattleStruct battleStruct, *gBattleStruct = &battleStruct;
struct ResourceFlags flags;
struct BattleResources resources = {.flags = &flags}, *gBattleResources = &resources;
struct ProtectStruct gProtectStructs[MAX_BATTLERS_COUNT];
struct BattleScripting gBattleScripting;
struct BattleEnigmaBerry gEnigmaBerries[MAX_BATTLERS_COUNT];
u8 gBattlerAttacker, gBattlerTarget = 1, gMoveResultFlags, gCritMultiplier, gLastUsedAbility;
u8 gBattleCommunication[BATTLE_COMMUNICATION_ENTRIES_COUNT];
u16 gCurrentMove, gBattleMovePower, gDynamicBasePower, gBattleWeather, gSideStatuses[NUM_BATTLE_SIDES];
u16 gLastLandedMoves[MAX_BATTLERS_COUNT], gLastHitByType[MAX_BATTLERS_COUNT];
u32 gBattleTypeFlags, gStatuses3[MAX_BATTLERS_COUNT], gHitMarker;
s32 gBattleMoveDamage;
const u8 *gBattlescriptCurrInstr;
static int roll;

u16 Random(void) { return roll; }
// Seat 0 attacks seat 1, in single battles without badges, Mud Sport or Water Sport.
u8 GetBattlerPosition(u8 battler) { return battler; }
u8 CountAliveMonsInBattle(u8 caseId) { return 1; }
void RecordAbilityBattle(u8 battler, u8 ability) {}
static bool8 ShouldGetStatBadgeBoost(u16 flag, u8 battler) { return FALSE; }
u8 AbilityBattleEffects(u8 caseID, u8 battler, u8 ability, u8 special, u16 move)
{
    return ability && (gBattleMons[0].ability == ability || gBattleMons[1].ability == ability);
}
#include "code.h"

static int find(const char *name)
{
    for (unsigned i = 0; i < ARRAY_COUNT(names); i++)
        if (!strcmp(names[i].name, name))
            return names[i].value;
    fprintf(stderr, "unknown name %s\n", name);
    exit(1);
}

static int number(void)
{
    int n;
    if (scanf("%d", &n) != 1)
        exit(1);
    return n;
}

static int name(void)
{
    char text[64];
    if (scanf("%63s", text) != 1)
        exit(1);
    return find(text);
}

int main(void)
{
    char move[64];
    static const u16 weathers[] = {0, B_WEATHER_RAIN_TEMPORARY, B_WEATHER_SUN_TEMPORARY, B_WEATHER_SANDSTORM_TEMPORARY, B_WEATHER_HAIL_TEMPORARY};

    gBattleScripting.dmgMultiplier = 1;
    while (scanf("%63s", move) == 1)
    {
        memset(gBattleMons, 0, sizeof gBattleMons);
        gCurrentMove = find(move);
        for (int i = 0; i < 2; i++)
        {
            struct BattlePokemon *m = &gBattleMons[i];
            m->species = name(), m->ability = name(), m->item = name();
            m->types[0] = name(), m->types[1] = name();
            m->level = number(), m->hp = number(), m->maxHP = number();
            m->attack = number(), m->defense = number(), m->spAttack = number(), m->spDefense = number();
            for (int k = 0; k < NUM_BATTLE_STATS; k++)
                m->statStages[k] = DEFAULT_STAT_STAGE;
            m->statStages[STAT_ATK] += number(), m->statStages[STAT_DEF] += number();
            m->statStages[STAT_SPATK] += number(), m->statStages[STAT_SPDEF] += number();
            m->status1 = (u32[]){0, STATUS1_BURN, STATUS1_PARALYSIS}[number()];
        }
        gBattleWeather = weathers[number()];
        gSideStatuses[1] = (number() ? SIDE_STATUS_REFLECT : 0);
        gSideStatuses[1] |= (number() ? SIDE_STATUS_LIGHTSCREEN : 0);
        gCritMultiplier = 1 + number();
        flags.flags[0] = number() ? RESOURCE_FLAG_FLASH_FIRE : 0;
        roll = number();
        gMoveResultFlags = 0;
        Cmd_damagecalc();
        Cmd_typecalc();
        ApplyRandomDmgMultiplier();
        printf("%d\n", gMoveResultFlags & MOVE_RESULT_DOESNT_AFFECT_FOE ? 0 : gBattleMoveDamage);
    }
}
