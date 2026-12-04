package sample_team.module.algorithm;

import adf.core.agent.communication.MessageManager;
import adf.core.agent.develop.DevelopData;
import adf.core.agent.info.AgentInfo;
import adf.core.agent.info.ScenarioInfo;
import adf.core.agent.info.WorldInfo;
import adf.core.agent.module.ModuleManager;
import adf.core.agent.precompute.PrecomputeData;
import adf.core.component.module.algorithm.Clustering;
import adf.core.component.module.algorithm.StaticClustering;
import java.math.BigInteger;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;
import rescuecore2.Constants;
import rescuecore2.config.Config;
import rescuecore2.misc.Pair;
import rescuecore2.standard.entities.Area;
import rescuecore2.standard.entities.Blockade;
import rescuecore2.standard.entities.Human;
import rescuecore2.standard.entities.StandardEntity;
import rescuecore2.standard.entities.StandardEntityURN;
import rescuecore2.worldmodel.Entity;
import rescuecore2.worldmodel.EntityID;

/**
 * Deterministic, fast, and empty-cluster-safe K-means clustering module.
 *
 * <p>Addresses three issues in {@code adf.impl.module.algorithm.KMeansClustering}:
 * <ol>
 *   <li>Replaces per-(entity, center) BFS path comparisons with multi-source
 *       Dijkstra from all cluster centers simultaneously, reducing each
 *       path-based assignment pass from O(V * K * (V + E)) to O((V + E) log V).</li>
 *   <li>Guards against empty clusters (preventing division by zero in centroid
 *       computation) and uses 64-bit sums to prevent coordinate overflow.</li>
 *   <li>Seeds the PRNG deterministically from {@code random.seed} in
 *       {@link ScenarioInfo#getRawConfig()} (or a fixed default seed when
 *       unset) and sorts entities/neighbors by {@link EntityID} so clustering
 *       results are reproducible across runs.</li>
 * </ol>
 */
public class SampleKMeansClustering extends StaticClustering {

  private static final String KEY_CLUSTER_SIZE = "clustering.size";
  private static final String KEY_CLUSTER_CENTER = "clustering.centers";
  private static final String KEY_CLUSTER_ENTITY = "clustering.entities.";
  private static final String KEY_ASSIGN_AGENT = "clustering.assign";

  private static final String KEY_DEVELOP_SEED =
      "sample_team.module.algorithm.SampleKMeansClustering.seed";
  private static final long DEFAULT_RANDOM_SEED = 0L;

  private static final Comparator<StandardEntity> BY_ENTITY_ID =
      Comparator.comparingInt(e -> e.getID().getValue());
  private static final Comparator<EntityID> BY_ID_VALUE =
      Comparator.comparingInt(EntityID::getValue);

  private final int repeatPrecompute;
  private final int repeatPreparate;
  private final long randomSeed;

  private Collection<StandardEntity> entities;
  private List<StandardEntity> centerList;
  private List<EntityID> centerIDs;
  private Map<Integer, List<StandardEntity>> clusterEntitiesList;
  private List<List<EntityID>> clusterEntityIDsList;

  private int clusterSize;
  private boolean assignAgentsFlag;

  private Map<EntityID, Integer> areaIdToNode;
  private int[][] adjNodes;
  private double[][] adjWeights;

  public SampleKMeansClustering(AgentInfo ai, WorldInfo wi, ScenarioInfo si,
      ModuleManager moduleManager, DevelopData developData) {
    super(ai, wi, si, moduleManager, developData);

    this.repeatPrecompute = developData.getInteger(
        "adf.impl.module.algorithm.KMeansClustering.repeatPrecompute", 7);
    this.repeatPreparate = developData.getInteger(
        "adf.impl.module.algorithm.KMeansClustering.repeatPreparate", 30);
    this.clusterSize = developData.getInteger(
        "adf.impl.module.algorithm.KMeansClustering.clusterSize", 5);

    if (this.agentInfo != null && this.agentInfo.me() != null) {
      StandardEntityURN urn = this.agentInfo.me().getStandardURN();
      if (StandardEntityURN.AMBULANCE_TEAM.equals(urn)) {
        this.clusterSize = this.scenarioInfo.getScenarioAgentsAt();
      } else if (StandardEntityURN.FIRE_BRIGADE.equals(urn)) {
        this.clusterSize = this.scenarioInfo.getScenarioAgentsFb();
      } else if (StandardEntityURN.POLICE_FORCE.equals(urn)) {
        this.clusterSize = this.scenarioInfo.getScenarioAgentsPf();
      }
    }

    this.assignAgentsFlag = developData.getBoolean(
        "adf.impl.module.algorithm.KMeansClustering.assignAgentsFlag", true);
    this.randomSeed = resolveRandomSeed(si, developData);

    this.clusterEntityIDsList = new ArrayList<>();
    this.centerIDs = new ArrayList<>();
    this.clusterEntitiesList = new HashMap<>();
    this.centerList = new ArrayList<>();
    this.entities = wi.getEntitiesOfType(
        StandardEntityURN.ROAD,
        StandardEntityURN.HYDRANT,
        StandardEntityURN.BUILDING,
        StandardEntityURN.REFUGE,
        StandardEntityURN.GAS_STATION,
        StandardEntityURN.AMBULANCE_CENTRE,
        StandardEntityURN.FIRE_STATION,
        StandardEntityURN.POLICE_OFFICE);
  }

  static long resolveRandomSeed(ScenarioInfo scenarioInfo,
      DevelopData developData) {
    if (developData != null) {
      String devSeed = developData.getString(KEY_DEVELOP_SEED, null);
      if (devSeed != null && !devSeed.trim().isEmpty()) {
        return parseSeedString(devSeed);
      }
    }
    if (scenarioInfo != null) {
      Config rawConfig = scenarioInfo.getRawConfig();
      if (rawConfig != null && rawConfig.isDefined(Constants.RANDOM_SEED_KEY)) {
        String configSeed = rawConfig.getValue(Constants.RANDOM_SEED_KEY, "");
        if (configSeed != null && !configSeed.trim().isEmpty()) {
          return parseSeedString(configSeed);
        }
      }
    }
    return DEFAULT_RANDOM_SEED;
  }

  static long parseSeedString(String rawSeed) {
    String trimmed = rawSeed.trim();
    try {
      return Long.parseLong(trimmed);
    } catch (NumberFormatException ignored) {
      // Try hexadecimal (matching rescuecore2.config.Config#getRandom).
    }
    try {
      return new BigInteger(trimmed, 16).longValue();
    } catch (NumberFormatException ignored) {
      // Fall back to deterministic 64-bit FNV-1a hash.
    }
    long hash = 0xcbf29ce484222325L;
    for (int i = 0; i < trimmed.length(); i++) {
      hash ^= trimmed.charAt(i);
      hash *= 0x100000001b3L;
    }
    return hash;
  }

  @Override
  public Clustering updateInfo(MessageManager messageManager) {
    super.updateInfo(messageManager);
    if (this.getCountUpdateInfo() >= 2) {
      return this;
    }
    this.centerList.clear();
    this.clusterEntitiesList.clear();
    return this;
  }

  @Override
  public Clustering precompute(PrecomputeData precomputeData) {
    super.precompute(precomputeData);
    if (this.getCountPrecompute() >= 2) {
      return this;
    }
    this.calcPathBased(this.repeatPrecompute);
    this.entities = null;

    precomputeData.setInteger(KEY_CLUSTER_SIZE, this.clusterSize);
    precomputeData.setEntityIDList(KEY_CLUSTER_CENTER, this.centerIDs);
    for (int i = 0; i < this.clusterSize; i++) {
      precomputeData.setEntityIDList(
          KEY_CLUSTER_ENTITY + i, this.clusterEntityIDsList.get(i));
    }
    precomputeData.setBoolean(KEY_ASSIGN_AGENT, this.assignAgentsFlag);
    return this;
  }

  @Override
  public Clustering resume(PrecomputeData precomputeData) {
    super.resume(precomputeData);
    if (this.getCountResume() >= 2) {
      return this;
    }
    this.entities = null;
    Integer savedSize = precomputeData.getInteger(KEY_CLUSTER_SIZE);
    this.clusterSize = (savedSize != null && savedSize > 0) ? savedSize : 0;

    List<EntityID> savedCenters =
        precomputeData.getEntityIDList(KEY_CLUSTER_CENTER);
    this.centerIDs = savedCenters != null
        ? new ArrayList<>(savedCenters)
        : new ArrayList<>();

    this.clusterEntityIDsList = new ArrayList<>(this.clusterSize);
    for (int i = 0; i < this.clusterSize; i++) {
      List<EntityID> ids =
          precomputeData.getEntityIDList(KEY_CLUSTER_ENTITY + i);
      this.clusterEntityIDsList.add(
          ids != null ? new ArrayList<>(ids) : new ArrayList<>());
    }
    Boolean savedAssign = precomputeData.getBoolean(KEY_ASSIGN_AGENT);
    this.assignAgentsFlag = savedAssign != null && savedAssign;
    return this;
  }

  @Override
  public Clustering preparate() {
    super.preparate();
    if (this.getCountPreparate() >= 2) {
      return this;
    }
    this.calcStandard(this.repeatPreparate);
    this.entities = null;
    return this;
  }

  @Override
  public int getClusterNumber() {
    return this.clusterSize;
  }

  @Override
  public int getClusterIndex(StandardEntity entity) {
    return entity == null ? -1 : this.getClusterIndex(entity.getID());
  }

  @Override
  public int getClusterIndex(EntityID id) {
    if (id == null) {
      return -1;
    }
    for (int i = 0; i < this.clusterEntityIDsList.size(); i++) {
      if (this.clusterEntityIDsList.get(i).contains(id)) {
        return i;
      }
    }
    return -1;
  }

  @Override
  public Collection<StandardEntity> getClusterEntities(int index) {
    if (index < 0 || index >= this.clusterEntityIDsList.size()) {
      return Collections.emptyList();
    }
    List<StandardEntity> result = this.clusterEntitiesList.get(index);
    if (result == null || result.isEmpty()) {
      List<EntityID> list = this.clusterEntityIDsList.get(index);
      result = new ArrayList<>(list.size());
      for (EntityID id : list) {
        result.add(this.worldInfo.getEntity(id));
      }
      this.clusterEntitiesList.put(index, result);
    }
    return result;
  }

  @Override
  public Collection<EntityID> getClusterEntityIDs(int index) {
    if (index < 0 || index >= this.clusterEntityIDsList.size()) {
      return Collections.emptyList();
    }
    return this.clusterEntityIDsList.get(index);
  }

  @Override
  public Clustering calc() {
    return this;
  }

  private void calcStandard(int repeat) {
    runKMeans(repeat, false);
  }

  private void calcPathBased(int repeat) {
    runKMeans(repeat, true);
  }

  private void runKMeans(int repeat, boolean usePathDistance) {
    initGraph(this.worldInfo);

    List<StandardEntity> entityList = new ArrayList<>(this.entities);
    entityList.sort(BY_ENTITY_ID);

    this.centerList = new ArrayList<>();
    this.clusterEntitiesList = new HashMap<>();
    this.centerIDs = new ArrayList<>();
    this.clusterEntityIDsList = new ArrayList<>();

    if (this.clusterSize <= 0 || entityList.isEmpty()) {
      this.clusterSize = Math.max(0, this.clusterSize);
      for (int i = 0; i < this.clusterSize; i++) {
        this.clusterEntitiesList.put(i, new ArrayList<>());
        this.clusterEntityIDsList.add(new ArrayList<>());
      }
      return;
    }

    Random random = new Random(this.randomSeed);
    initCenters(entityList, random);

    for (int iter = 0; iter < repeat; iter++) {
      assignEntitiesToClusters(entityList, usePathDistance);
      updateCenters();
    }

    assignEntitiesToClusters(entityList, usePathDistance);

    if (this.assignAgentsFlag) {
      Map<Integer, double[]> centerDistanceCache = new HashMap<>();
      assignAgentsOfType(StandardEntityURN.FIRE_BRIGADE, centerDistanceCache);
      assignAgentsOfType(StandardEntityURN.POLICE_FORCE, centerDistanceCache);
      assignAgentsOfType(StandardEntityURN.AMBULANCE_TEAM, centerDistanceCache);
    }

    for (StandardEntity center : this.centerList) {
      this.centerIDs.add(center.getID());
    }
    for (int index = 0; index < this.clusterSize; index++) {
      List<StandardEntity> members = this.clusterEntitiesList.get(index);
      List<EntityID> ids = new ArrayList<>(members.size());
      for (StandardEntity member : members) {
        ids.add(member.getID());
      }
      this.clusterEntityIDsList.add(ids);
    }
  }

  private void initCenters(List<StandardEntity> entityList, Random random) {
    List<StandardEntity> pool = new ArrayList<>(entityList);
    int distinctCount = Math.min(this.clusterSize, pool.size());
    for (int i = 0; i < distinctCount; i++) {
      int pick = i + random.nextInt(pool.size() - i);
      StandardEntity chosen = pool.get(pick);
      pool.set(pick, pool.get(i));
      pool.set(i, chosen);
      this.centerList.add(chosen);
    }
    for (int i = distinctCount; i < this.clusterSize; i++) {
      this.centerList.add(pool.get(i % pool.size()));
    }
    for (int i = 0; i < this.clusterSize; i++) {
      this.clusterEntitiesList.put(i, new ArrayList<>());
    }
  }

  private void assignEntitiesToClusters(List<StandardEntity> entityList,
      boolean usePathDistance) {
    this.clusterEntitiesList.clear();
    for (int i = 0; i < this.clusterSize; i++) {
      this.clusterEntitiesList.put(i, new ArrayList<>());
    }

    int[] ownerCluster = usePathDistance ? runMultiSourceDijkstra() : null;

    for (StandardEntity entity : entityList) {
      int clusterIndex = -1;
      if (ownerCluster != null) {
        Integer node = this.areaIdToNode.get(entity.getID());
        if (node != null) {
          clusterIndex = ownerCluster[node];
        }
      }
      if (clusterIndex < 0) {
        clusterIndex = getNearestCenterIndexByLine(entity);
      }
      this.clusterEntitiesList.get(clusterIndex).add(entity);
    }
  }

  private void updateCenters() {
    Set<EntityID> currentCenterIDs = new HashSet<>();
    for (StandardEntity center : this.centerList) {
      currentCenterIDs.add(center.getID());
    }

    List<Integer> emptyClusterIndices = new ArrayList<>();

    for (int index = 0; index < this.clusterSize; index++) {
      List<StandardEntity> members = this.clusterEntitiesList.get(index);
      if (members == null || members.isEmpty()) {
        emptyClusterIndices.add(index);
        continue;
      }

      long sumX = 0L;
      long sumY = 0L;
      int validCount = 0;
      for (StandardEntity entity : members) {
        Pair<Integer, Integer> location = this.worldInfo.getLocation(entity);
        if (location != null) {
          sumX += location.first();
          sumY += location.second();
          validCount++;
        }
      }

      if (validCount == 0) {
        emptyClusterIndices.add(index);
        continue;
      }

      int centerX = (int) (sumX / validCount);
      int centerY = (int) (sumY / validCount);
      StandardEntity nearest = getNearestEntityByLine(members, centerX, centerY);
      StandardEntity resolved = resolveCenterArea(nearest);
      if (resolved != null) {
        this.centerList.set(index, resolved);
        currentCenterIDs.add(resolved.getID());
      }
    }

    // Deterministically re-seed empty clusters without dividing by zero.
    for (int emptyIndex : emptyClusterIndices) {
      StandardEntity replacement = pickReplacementCenter(currentCenterIDs);
      if (replacement != null) {
        this.centerList.set(emptyIndex, replacement);
        currentCenterIDs.add(replacement.getID());
      }
    }
  }

  private StandardEntity pickReplacementCenter(Set<EntityID> usedCenterIDs) {
    int donorIndex = -1;
    int maxSize = 1;
    for (int i = 0; i < this.clusterSize; i++) {
      List<StandardEntity> members = this.clusterEntitiesList.get(i);
      if (members != null && members.size() > maxSize) {
        maxSize = members.size();
        donorIndex = i;
      }
    }
    if (donorIndex < 0) {
      return null;
    }

    StandardEntity donorCenter = this.centerList.get(donorIndex);
    Pair<Integer, Integer> donorLoc = this.worldInfo.getLocation(donorCenter);
    List<StandardEntity> donorMembers = this.clusterEntitiesList.get(donorIndex);

    StandardEntity farthest = null;
    double maxDist = -1.0;
    for (StandardEntity candidate : donorMembers) {
      if (usedCenterIDs.contains(candidate.getID())) {
        continue;
      }
      Pair<Integer, Integer> loc = this.worldInfo.getLocation(candidate);
      double dist = (donorLoc != null && loc != null)
          ? Math.hypot(
              loc.first() - donorLoc.first(), loc.second() - donorLoc.second())
          : 0.0;
      if (farthest == null || dist > maxDist
          || (dist == maxDist
              && candidate.getID().getValue() < farthest.getID().getValue())) {
        farthest = candidate;
        maxDist = dist;
      }
    }

    if (farthest != null) {
      donorMembers.remove(farthest);
      return resolveCenterArea(farthest);
    }
    return null;
  }

  private StandardEntity resolveCenterArea(StandardEntity entity) {
    if (entity instanceof Area) {
      return entity;
    }
    if (entity instanceof Human) {
      return this.worldInfo.getEntity(((Human) entity).getPosition());
    }
    if (entity instanceof Blockade) {
      return this.worldInfo.getEntity(((Blockade) entity).getPosition());
    }
    return entity;
  }

  private void assignAgentsOfType(StandardEntityURN urn,
      Map<Integer, double[]> centerDistanceCache) {
    List<StandardEntity> agents =
        new ArrayList<>(this.worldInfo.getEntitiesOfType(urn));
    agents.sort(BY_ENTITY_ID);
    assignAgents(agents, centerDistanceCache);
  }

  private void assignAgents(List<StandardEntity> agentList,
      Map<Integer, double[]> centerDistanceCache) {
    int clusterIndex = 0;
    while (!agentList.isEmpty()) {
      StandardEntity center = this.centerList.get(clusterIndex);
      double[] distFromCenter = centerDistanceCache.computeIfAbsent(
          clusterIndex, idx -> runSingleSourceDijkstra(center.getID()));

      StandardEntity nearestAgent =
          getNearestAgent(agentList, center, distFromCenter);
      this.clusterEntitiesList.get(clusterIndex).add(nearestAgent);
      agentList.remove(nearestAgent);

      clusterIndex++;
      if (clusterIndex >= this.clusterSize) {
        clusterIndex = 0;
      }
    }
  }

  private StandardEntity getNearestAgent(List<StandardEntity> agentList,
      StandardEntity center, double[] distFromCenter) {
    Pair<Integer, Integer> centerLoc = this.worldInfo.getLocation(center);
    StandardEntity best = null;
    double bestPathDist = Double.POSITIVE_INFINITY;
    double bestLineDist = Double.POSITIVE_INFINITY;

    for (StandardEntity agent : agentList) {
      StandardEntity pos = (agent instanceof Human)
          ? this.worldInfo.getPosition((Human) agent)
          : agent;
      double pathDist = Double.POSITIVE_INFINITY;
      if (distFromCenter != null && pos != null) {
        Integer node = this.areaIdToNode.get(pos.getID());
        if (node != null) {
          pathDist = distFromCenter[node];
        }
      }

      Pair<Integer, Integer> posLoc =
          pos != null ? this.worldInfo.getLocation(pos) : null;
      double lineDist = (centerLoc != null && posLoc != null)
          ? Math.hypot(
              posLoc.first() - centerLoc.first(),
              posLoc.second() - centerLoc.second())
          : Double.POSITIVE_INFINITY;

      if (best == null
          || pathDist < bestPathDist
          || (pathDist == bestPathDist && lineDist < bestLineDist)
          || (pathDist == bestPathDist && lineDist == bestLineDist
              && agent.getID().getValue() < best.getID().getValue())) {
        best = agent;
        bestPathDist = pathDist;
        bestLineDist = lineDist;
      }
    }
    return best;
  }

  private int getNearestCenterIndexByLine(StandardEntity target) {
    Pair<Integer, Integer> loc = this.worldInfo.getLocation(target);
    if (loc == null) {
      return 0;
    }
    int targetX = loc.first();
    int targetY = loc.second();
    int bestIndex = 0;
    double bestDist = Double.POSITIVE_INFINITY;
    for (int i = 0; i < this.centerList.size(); i++) {
      Pair<Integer, Integer> cLoc =
          this.worldInfo.getLocation(this.centerList.get(i));
      double dist = (cLoc != null)
          ? Math.hypot(cLoc.first() - targetX, cLoc.second() - targetY)
          : Double.POSITIVE_INFINITY;
      if (dist < bestDist) {
        bestDist = dist;
        bestIndex = i;
      }
    }
    return bestIndex;
  }

  private StandardEntity getNearestEntityByLine(
      List<StandardEntity> candidates, int targetX, int targetY) {
    StandardEntity best = null;
    double bestDist = Double.POSITIVE_INFINITY;
    for (StandardEntity entity : candidates) {
      Pair<Integer, Integer> loc = this.worldInfo.getLocation(entity);
      double dist = (loc != null)
          ? Math.hypot(loc.first() - targetX, loc.second() - targetY)
          : Double.POSITIVE_INFINITY;
      if (best == null || dist < bestDist
          || (dist == bestDist
              && entity.getID().getValue() < best.getID().getValue())) {
        best = entity;
        bestDist = dist;
      }
    }
    return best;
  }

  private void initGraph(WorldInfo world) {
    List<Area> areas = new ArrayList<>();
    for (Entity next : world) {
      if (next instanceof Area) {
        areas.add((Area) next);
      }
    }
    areas.sort(Comparator.comparingInt(a -> a.getID().getValue()));

    int n = areas.size();
    this.areaIdToNode = new HashMap<>(n * 2);
    int[] xs = new int[n];
    int[] ys = new int[n];
    List<Set<Integer>> adjSets = new ArrayList<>(n);

    for (int i = 0; i < n; i++) {
      Area area = areas.get(i);
      this.areaIdToNode.put(area.getID(), i);
      Pair<Integer, Integer> loc = world.getLocation(area);
      xs[i] = loc != null ? loc.first() : 0;
      ys[i] = loc != null ? loc.second() : 0;
      adjSets.add(new LinkedHashSet<>());
    }

    for (int u = 0; u < n; u++) {
      Area area = areas.get(u);
      List<EntityID> neighbours = area.getNeighbours();
      if (neighbours == null) {
        continue;
      }
      List<EntityID> sortedNeighbours = new ArrayList<>(neighbours);
      sortedNeighbours.sort(BY_ID_VALUE);
      for (EntityID nbId : sortedNeighbours) {
        Integer v = this.areaIdToNode.get(nbId);
        if (v != null && v != u) {
          adjSets.get(u).add(v);
          adjSets.get(v).add(u);
        }
      }
    }

    this.adjNodes = new int[n][];
    this.adjWeights = new double[n][];
    for (int u = 0; u < n; u++) {
      Set<Integer> nbs = adjSets.get(u);
      int deg = nbs.size();
      int[] nodes = new int[deg];
      double[] weights = new double[deg];
      int idx = 0;
      for (int v : nbs) {
        nodes[idx] = v;
        weights[idx] = Math.hypot(xs[u] - xs[v], ys[u] - ys[v]);
        idx++;
      }
      this.adjNodes[u] = nodes;
      this.adjWeights[u] = weights;
    }
  }

  private int[] runMultiSourceDijkstra() {
    int n = this.adjNodes.length;
    double[] dist = new double[n];
    int[] owner = new int[n];
    Arrays.fill(dist, Double.POSITIVE_INFINITY);
    Arrays.fill(owner, -1);

    PriorityQueue<DijkstraState> pq = new PriorityQueue<>();
    for (int c = 0; c < this.centerList.size(); c++) {
      Integer node = this.areaIdToNode.get(this.centerList.get(c).getID());
      if (node != null && dist[node] > 0.0) {
        dist[node] = 0.0;
        owner[node] = c;
        pq.add(new DijkstraState(0.0, c, node));
      }
    }

    while (!pq.isEmpty()) {
      DijkstraState cur = pq.poll();
      int u = cur.node;
      if (cur.distance > dist[u]
          || (cur.distance == dist[u] && cur.cluster > owner[u])) {
        continue;
      }
      int[] nbs = this.adjNodes[u];
      double[] wts = this.adjWeights[u];
      for (int i = 0; i < nbs.length; i++) {
        int v = nbs[i];
        double nd = cur.distance + wts[i];
        if (nd < dist[v] || (nd == dist[v] && cur.cluster < owner[v])) {
          dist[v] = nd;
          owner[v] = cur.cluster;
          pq.add(new DijkstraState(nd, cur.cluster, v));
        }
      }
    }
    return owner;
  }

  private double[] runSingleSourceDijkstra(EntityID sourceId) {
    Integer startNode = this.areaIdToNode.get(sourceId);
    if (startNode == null) {
      return null;
    }
    int n = this.adjNodes.length;
    double[] dist = new double[n];
    Arrays.fill(dist, Double.POSITIVE_INFINITY);
    dist[startNode] = 0.0;

    PriorityQueue<DijkstraState> pq = new PriorityQueue<>();
    pq.add(new DijkstraState(0.0, 0, startNode));

    while (!pq.isEmpty()) {
      DijkstraState cur = pq.poll();
      int u = cur.node;
      if (cur.distance > dist[u]) {
        continue;
      }
      int[] nbs = this.adjNodes[u];
      double[] wts = this.adjWeights[u];
      for (int i = 0; i < nbs.length; i++) {
        int v = nbs[i];
        double nd = cur.distance + wts[i];
        if (nd < dist[v]) {
          dist[v] = nd;
          pq.add(new DijkstraState(nd, 0, v));
        }
      }
    }
    return dist;
  }

  private static final class DijkstraState implements Comparable<DijkstraState> {
    final double distance;
    final int cluster;
    final int node;

    DijkstraState(double distance, int cluster, int node) {
      this.distance = distance;
      this.cluster = cluster;
      this.node = node;
    }

    @Override
    public int compareTo(DijkstraState other) {
      int cmp = Double.compare(this.distance, other.distance);
      if (cmp != 0) {
        return cmp;
      }
      cmp = Integer.compare(this.cluster, other.cluster);
      if (cmp != 0) {
        return cmp;
      }
      return Integer.compare(this.node, other.node);
    }
  }
}
