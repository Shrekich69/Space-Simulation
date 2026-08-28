#include <cstddef>
#include <string>
#include <vector>
#include <random>
#include <thread>

#include <glm/glm.hpp>
#include <glm/ext.hpp>

#include <glad/glad.h>
#include <SDL3/SDL.h>
#include <SDL3/SDL_opengl.h>

#include <imgui/imgui.h>
#include <imgui/backends/imgui_impl_opengl3.h>
#include <imgui/backends/imgui_impl_sdl3.h>


constexpr SDL_InitFlags INIT_FLAGS{SDL_INIT_VIDEO};

constexpr glm::vec2       WINDOW_SIZE{1'920, 1'200};
constexpr SDL_WindowFlags WINDOW_FLAGS{SDL_WINDOW_OPENGL | SDL_WINDOW_FULLSCREEN};

constexpr int SCREEN_STEP{10};

constexpr int VSYNC{0};

constexpr size_t DEFAULT_PARTICLES_AMOUNT{200};
constexpr size_t MAX_PARTICLES_AMOUNT{10'000};
constexpr float SPAWN_RADIUS{750};

constexpr float CURSOR_RADIUS{10};

// The real gravitational constant 6.6743
constexpr float GRAVITATIONAL_CONSTANT{15};

constexpr float MIN_PARTICLE_VELOCITY{0.0f};
constexpr float MAX_PARTICLE_VELOCITY{10.0f};

constexpr float MIN_PARTICLE_MASS{2.0f};
constexpr float MAX_PARTICLE_MASS{4.0f};
constexpr float PARTICLE_SCALE{0.5f};

constexpr float INITIAL_TANGENTIAL_SPEED_MIN{6.0f};
constexpr float INITIAL_TANGENTIAL_SPEED_MAX{20.0f};
constexpr float INITIAL_TANGENTIAL_SPEED_RADIUS_EXPONENT{0.5f};

constexpr float INITIAL_RADIAL_SPEED_MAX{0.01f};

// Prevents singular acceleration at extremly short distances
constexpr float GRAVITY_SOFTENING{3.0f};

constexpr float PHYSICS_DT{1.0f / 120.0f};
constexpr int MAX_PHYSICS_STEPS_PER_FRAME{8};

// A particle starts turning yellow at 25% of total system mass
constexpr float YELLOW_TRANSITION_START_MASS_FRACTION{0.25f};

constexpr glm::vec4 BACKGROUND_COLOR{0.0f, 0.0f, 0.1f, 1.0f};


inline const glm::vec2 windowCenter() { return WINDOW_SIZE / 2.0f; }


bool appInit(SDL_Window* &window, SDL_GLContext &gl_context, ImGuiIO& io)
{
    SDL_SetAppMetadata("Space Simulation", "0.1", "com.shrekich.spacesimulation");

    if (!SDL_Init(INIT_FLAGS))
    {
        SDL_Log("Failed initializing SDL3: %s", SDL_GetError());
        return false;
    }

    const char glsl_version[] = "#version 330 core";
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);

    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_STENCIL_SIZE, 8);

    float main_scale = SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
    window = SDL_CreateWindow("Space Simulation", WINDOW_SIZE.x, WINDOW_SIZE.y, WINDOW_FLAGS);
    if (!window)
    {
        SDL_Log("Failed creating window: %s", SDL_GetError());
        return false;
    }
    gl_context = SDL_GL_CreateContext(window);
    if (!gl_context)
    {
        SDL_Log("Failed creating GL context: %s", SDL_GetError());
        return false;
    }
    if (!gladLoadGLLoader((GLADloadproc)SDL_GL_GetProcAddress))
    {
        SDL_Log("Failed initializing GLAD: %u", glGetError());
        return false;
    }

    SDL_GL_MakeCurrent(window, gl_context);
    SDL_GL_SetSwapInterval(VSYNC);
    SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    SDL_ShowWindow(window);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    io = ImGui::GetIO();
    static_cast<void>(io);
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.ScaleAllSizes(main_scale);
    style.FontScaleDpi = main_scale;

    ImGui_ImplOpenGL3_Init(glsl_version);
    ImGui_ImplSDL3_InitForOpenGL(window, gl_context);

    return true;
}


GLuint createShader(const char* shader_vertex, const char* shader_fragment)
{
    int success = 0;
    char infoLog[512];

    GLuint vertShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertShader, 1, &shader_vertex, nullptr);
    glCompileShader(vertShader);
    // Check for vertex shader compilation errors if any
    glGetShaderiv(vertShader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        glGetShaderInfoLog(vertShader, 512, nullptr, infoLog);
        SDL_Log("Vertex shader compilation error: %s", infoLog);
    }

    GLuint fragShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragShader, 1, &shader_fragment, nullptr);
    glCompileShader(fragShader);
    // Check for fragment shader compilation errors if any
    glGetShaderiv(fragShader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        glGetShaderInfoLog(fragShader, 512, nullptr, infoLog);
        SDL_Log("Fragment shader compilation error: %s", infoLog);
    }

    GLuint id = glCreateProgram();
    glAttachShader(id, vertShader);
    glAttachShader(id, fragShader);
    glLinkProgram(id);
    // Get program errors
    glGetProgramiv(id, GL_LINK_STATUS, &success);
    if (!success)
    {
        glGetProgramInfoLog(id, 512, nullptr, infoLog);
        SDL_Log("Program linking error: %s", infoLog);
    }

    glDeleteShader(vertShader);
    glDeleteShader(fragShader);

    return id;
}


struct ParticlesParameters
{
    size_t amount{0};
    
    std::vector<float> poss_x;
    std::vector<float> poss_y;
    
    std::vector<float> vels_x;
    std::vector<float> vels_y;
    
    std::vector<float> masses;
};


// void updateParticlePhysics(const ParticlesParameters &curr_frame,
//     ParticlesParameters &next_frame,
//     size_t start_ind,
//     size_t end_ind,
//     float delta_time)
// {
//     // Calculate accelerations
//     for (size_t i = start_ind; i < end_ind; ++i)
//     {
//         glm::vec2 forces{0.0f};

//         glm::vec2 pos_i{curr_frame.poss_x[i], curr_frame.poss_y[i]};

//         for (size_t j = 0; j < curr_frame.amount; ++j)
//         {
//             glm::vec2 pos_j{curr_frame.poss_x[j], curr_frame.poss_y[j]};

//             glm::vec2 delta = pos_j - pos_i;
//             float distance_sqr = glm::length(delta) + 1e-4f;
//             float distance = glm::sqrt(distance_sqr);

//             float force = (GRAVITATIONAL_CONSTANT * curr_frame.masses[i] * curr_frame.masses[j]) / distance_sqr;
//             forces = glm::vec2{force} * glm::vec2{delta.x / distance, delta.y / distance};
//         }

//         glm::vec2 accelerations = forces / glm::vec2{curr_frame.masses[i]};

//         // Intergrate positions
//         next_frame.vels_x[i] = curr_frame.vels_x[i] + accelerations.x * delta_time;
//         next_frame.vels_y[i] = curr_frame.vels_y[i] + accelerations.y * delta_time;

//         next_frame.poss_x[i] = curr_frame.poss_x[i] + next_frame.vels_x[i] * delta_time;
//         next_frame.poss_y[i] = curr_frame.poss_y[i] + next_frame.vels_y[i] * delta_time;
//     }
// }


class Particles
{
private:
    void resizeVectors();

    int64_t findHoveredParticle(glm::vec2 mouse_position, glm::vec2 screen_position) const;
    void particleInfoWindow(int64_t i) const;

    void calculateAccelerations();
    void integratePositions(float delta_time);
    void finishVelocityUpdate(float delta_time);

    void mergeCollidingParticles();

public:
    Particles(size_t amount)
     : amount{amount}
    {
        if (amount == 0)
            amount = 1;

        resizeVectors();

        glm::vec2 win_center = windowCenter();

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> radius_distrib{-SPAWN_RADIUS, SPAWN_RADIUS};
        std::uniform_real_distribution<float> angle_distrib{0, 360};
        std::uniform_real_distribution<float> mass_distrib{MIN_PARTICLE_MASS, MAX_PARTICLE_MASS};

        for (size_t i = 0; i < amount; ++i)
        {
            float random_radius = radius_distrib(gen);
            float random_angle = angle_distrib(gen);
            glm::vec2 particle_position{win_center.x + random_radius * glm::cos(random_angle), win_center.y + random_radius * glm::sin(random_angle)};

            glm::vec2 radial_direction{glm::cos(random_angle), glm::sin(random_angle)};
            // Clockwise direction
            glm::vec2 tangential_direction{-radial_direction.y, radial_direction.x};

            glm::vec2 particle_velocity{random_radius};
            particle_velocity *= tangential_direction;

            createParticle(
                particle_position,
                particle_velocity,
                mass_distrib(gen),
                i);
        }
    }
    ~Particles() = default;

    // ParticlesParameters m_current_frame_params;
    // ParticlesParameters m_next_frame_params;

    bool lock_particle_info{false};
    bool follow_particle{false};
    int64_t particle_info_index{-1};
    int64_t following_particle_index{-1};

    size_t amount{0};
    
    std::vector<float> poss_x;
    std::vector<float> poss_y;
    
    std::vector<float> vels_x;
    std::vector<float> vels_y;
    
    std::vector<float> acls_x;
    std::vector<float> acls_y;
    
    std::vector<float> masses;

    void createParticle(glm::vec2 position, glm::vec2 velocity, float mass, size_t i);

    inline void lockHoverdParticleInfo() { lock_particle_info = !lock_particle_info; }
    bool showHoveredParticleInfo(glm::vec2 mouse_position, glm::vec2 screen_position, float zoom);
    inline void lockFollowParticle() { follow_particle = !follow_particle; }
    bool followParticle(glm::vec2 mouse_position, glm::vec2 &screen_position, float zoom);

    void update(float delta_time);
};


void Particles::resizeVectors()
{
    //Positions
    poss_x.resize(amount);
    poss_y.resize(amount);
    // Velocities
    vels_x.resize(amount);
    vels_y.resize(amount);
    // Accelerations
    acls_x.resize(amount);
    acls_y.resize(amount);
    // Masses
    masses.resize(amount);
}


void Particles::createParticle(glm::vec2 position, glm::vec2 velocity, float mass, size_t i)
{
    if (i >= amount)
        i = amount - 1; // If i greater than m_amount then make i the last index of vectors

    // Add position
    poss_x[i] = position.x;
    poss_y[i] = position.y;
    // Add velocity
    vels_x[i] = velocity.x;
    vels_y[i] = velocity.y;
    // Add mass
    masses[i] = mass;
}


void Particles::calculateAccelerations()
{
    std::fill(acls_x.begin(), acls_x.end(), 0.0f);
    std::fill(acls_y.begin(), acls_y.end(), 0.0f);

    constexpr float softening_sqr = GRAVITY_SOFTENING * GRAVITY_SOFTENING;

    for (size_t i = 0; i < amount; ++i)
    {
        for (size_t j = i + 1; j < amount; ++j)
        {
            glm::vec2 pos_i{poss_x[i], poss_y[i]};
            glm::vec2 pos_j{poss_x[j], poss_y[j]};

            glm::vec2 delta = pos_j - pos_i;
            float softened_distance_sqr = glm::length(delta) + softening_sqr;

            float inverse_distance = 1.0f / glm::sqrt(softened_distance_sqr);
            float inverse_distance_cubed = inverse_distance * inverse_distance * inverse_distance;

            float common_factor = GRAVITATIONAL_CONSTANT * inverse_distance_cubed;

            acls_x[i] += delta.x * common_factor * masses[j];
            acls_y[i] += delta.y * common_factor * masses[j];
            
            acls_x[j] -= delta.x * common_factor * masses[i];
            acls_y[j] -= delta.y * common_factor * masses[i];
        }
    }
}


void Particles::integratePositions(float delta_time)
{
    for (size_t i = 0; i < amount; ++i)
    {
        vels_x[i] += acls_x[i] * (delta_time * 0.5f);
        vels_y[i] += acls_y[i] * (delta_time * 0.5f);

        poss_x[i] += vels_x[i] * delta_time;
        poss_y[i] += vels_y[i] * delta_time;
    }
}


void Particles::mergeCollidingParticles()
{
    for (size_t i = 0; i < amount; ++i)
    {
        glm::vec2 pos_i{poss_x[i], poss_y[i]};
        float particle_i_radius = masses[i] * PARTICLE_SCALE;
        for (size_t j = i + 1; j < amount; ++j)
        {
            glm::vec2 pos_j{poss_x[j], poss_y[j]};

            glm::vec2 delta = pos_j - pos_i;
            float distance = glm::length(delta);

            float particle_j_radius = masses[j] * PARTICLE_SCALE;

            float sum_rad = particle_i_radius + particle_j_radius;
            if (distance < sum_rad)
            {
                --amount;

                // Mass
                float combined_mass = masses[i] + masses[j];
                // Position
                float combined_pos_x = (poss_x[i] * masses[i] + poss_x[j] * masses[j]) / combined_mass;
                float combined_pos_y = (poss_y[i] * masses[i] + poss_y[j] * masses[j]) / combined_mass;
                // Velocity
                float combined_vel_x = (vels_x[i] * masses[i] + vels_x[j] * masses[j]) / combined_mass;
                float combined_vel_y = (vels_y[i] * masses[i] + vels_y[j] * masses[j]) / combined_mass;

                // Position
                poss_x[i] = combined_pos_x;
                poss_y[i] = combined_pos_y;
                // Velocity
                vels_x[i] = combined_vel_x;
                vels_y[i] = combined_vel_y;
                // Mass
                masses[i] = combined_mass;
                
                // Swap remove position
                poss_x[j] = poss_x[amount];
                poss_y[j] = poss_y[amount];
                // Swap remove velocity
                vels_x[j] = vels_x[amount];
                vels_y[j] = vels_y[amount];
                // Swap remove mass
                masses[j] = masses[amount];

                resizeVectors();

                if (j == following_particle_index)
                    following_particle_index = i;
            }
        }
    }
}


void Particles::finishVelocityUpdate(float delta_time)
{
    for (size_t i = 0; i < amount; ++i)
    {
        vels_x[i] += acls_x[i] * (delta_time * 0.5f);
        vels_y[i] += acls_y[i] * (delta_time * 0.5f);
    }
}


void Particles::update(float delta_time)
{
    calculateAccelerations();
    integratePositions(delta_time);

    mergeCollidingParticles();

    calculateAccelerations();
    finishVelocityUpdate(delta_time);
}


void Particles::particleInfoWindow(int64_t i) const
{
    std::string particle_info = std::string{"Particle "} + std::to_string(i + 1);
    ImGui::Begin("Info");
    ImGui::Text("%s", particle_info.c_str());
    ImGui::Separator();
    ImGui::Text("Position: %.2f, %.2f", poss_x[i], poss_y[i]);
    ImGui::Text("Acceleration: %f, %f", acls_x[i], acls_y[i]);
    ImGui::Text("Velocity: %f, %f", vels_x[i], vels_y[i]);
    ImGui::Text("Mass: %.3f", masses[i]);
    ImGui::End();
}


bool Particles::showHoveredParticleInfo(glm::vec2 mouse_position, glm::vec2 screen_position, float zoom)
{
    if (lock_particle_info && particle_info_index != -1)
    {
        ImGui::Begin("Info");
        ImGui::Dummy({0.0f, 10.0f});
        ImGui::End();
        particleInfoWindow(particle_info_index);
        return true;
    }

    for (size_t i = 0; i < amount; ++i)
    {
        glm::vec2 particle_position{poss_x[i], poss_y[i]};
        particle_position = (particle_position + screen_position) * zoom;
        glm::vec2 delta = mouse_position - particle_position;
        float distance = glm::length(delta);

        float mouse_particle_radiuses_sum = CURSOR_RADIUS * zoom + masses[i] * PARTICLE_SCALE;
        if (distance < mouse_particle_radiuses_sum)
        {
            particle_info_index = static_cast<int64_t>(i);
            ImGui::Begin("Info");
            ImGui::Dummy({0.0f, 10.0f});
            ImGui::End();
            particleInfoWindow(particle_info_index);
            return true;
        }
    }
    
    return false;
}


bool Particles::followParticle(glm::vec2 mouse_position, glm::vec2 &screen_position, float zoom)
{
    if (follow_particle && following_particle_index != -1)
    {
        glm::vec2 particle_position{poss_x[following_particle_index], poss_y[following_particle_index]};
        particle_position = (particle_position + screen_position) * zoom;
        screen_position -= particle_position - WINDOW_SIZE / glm::vec2{2.0f};

        ImGui::Begin("Info");
        ImGui::Dummy({0.0f, 10.0f});
        ImGui::Text("Following");
        ImGui::End();
        particleInfoWindow(following_particle_index);

        return true;
    }

    for (size_t i = 0; i < amount; ++i)
    {
        glm::vec2 particle_position{poss_x[i], poss_y[i]};
        particle_position = (particle_position + screen_position) * zoom;
        glm::vec2 delta = mouse_position - particle_position;
        float distance = glm::length(delta);

        float mouse_particle_radiuses_sum = CURSOR_RADIUS + masses[i] * PARTICLE_SCALE;
        if (distance < mouse_particle_radiuses_sum)
        {
            following_particle_index = static_cast<int64_t>(i);
            return true;
        }
    }

    return false;
}


class ParticlesRenderer
{
    struct ParticleInstanceData
    {
        glm::vec2 position;
        float mass;
    };

private:
   const std::vector<float> m_vertices{
        -1.0f, 1.0f,
        1.0f, 1.0f,
        1.0f, -1.0f,
        -1.0f, -1.0f
    };
    const std::vector<Uint8> m_indices{
        0, 1, 2,
        0, 2, 3
    };
    GLuint m_vao{0};
    GLuint m_vbo_quad{0};
    GLuint m_vbo_instance{0};
    GLuint m_ebo{0};

public:
    ParticlesRenderer()
    {
        glGenVertexArrays(1, &m_vao);
        glGenBuffers(1, &m_vbo_quad);
        glGenBuffers(1, &m_vbo_instance);
        glGenBuffers(1, &m_ebo);

        glBindVertexArray(m_vao);

        glBindBuffer(GL_ARRAY_BUFFER, m_vbo_quad);
        glBufferData(GL_ARRAY_BUFFER, m_vertices.size() * sizeof(float), m_vertices.data(), GL_STATIC_DRAW);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, m_indices.size() * sizeof(uint8_t), m_indices.data(), GL_STATIC_DRAW);

        // Vertex positions
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(0);

        glBindBuffer(GL_ARRAY_BUFFER, m_vbo_instance);
        glBufferData(GL_ARRAY_BUFFER, MAX_PARTICLES_AMOUNT * sizeof(ParticleInstanceData), nullptr, GL_STREAM_DRAW);

        // Particle position
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(ParticleInstanceData), (void*)offsetof(ParticleInstanceData, position));
        glEnableVertexAttribArray(1);
        glVertexAttribDivisor(1, 1);

        // Particle mass
        glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, sizeof(ParticleInstanceData), (void*)offsetof(ParticleInstanceData, mass));
        glEnableVertexAttribArray(2);
        glVertexAttribDivisor(2, 1);

        glBindVertexArray(0);

        if (glGetError() != 0)
            SDL_Log("GL error in Particles::initOpenGLArrays");
    }

    ~ParticlesRenderer()
    {
        glDeleteBuffers(1, &m_ebo);
        glDeleteBuffers(1, &m_vbo_instance);
        glDeleteBuffers(1, &m_vbo_quad);
        glBindVertexArray(0);
        glDeleteVertexArrays(1, &m_vao);
    }

    void render(Particles* particles, float zoom, glm::vec2 screen_position, GLuint shader_id) const;
};


void ParticlesRenderer::render(Particles* particles, float zoom, glm::vec2 screen_position, GLuint shader_id) const
{
    size_t amount = particles->amount;
    if (amount == 0)
        return;

    static std::vector<ParticleInstanceData> instance_buffer;
    instance_buffer.resize(amount);

    const std::vector<float> poss_x = particles->poss_x;
    const std::vector<float> poss_y = particles->poss_y;
    const std::vector<float> masses = particles->masses;

    for (size_t i = 0; i < amount; ++i)
    {
        instance_buffer[i].position = (glm::vec2{poss_x[i], poss_y[i]} + screen_position) * zoom;
        instance_buffer[i].mass = masses[i];
    }

    glBindBuffer(GL_ARRAY_BUFFER, m_vbo_instance);
    glBufferSubData(GL_ARRAY_BUFFER, 0, amount * sizeof(ParticleInstanceData), instance_buffer.data());

    glUseProgram(shader_id);
    glBindVertexArray(m_vao);

    GLuint uni_proj = glGetUniformLocation(shader_id, "proj");
    GLuint uni_particle_scale = glGetUniformLocation(shader_id, "particle_scale");
    glm::mat4 proj = glm::ortho(0.0f, WINDOW_SIZE.x, WINDOW_SIZE.y, 0.0f);
    glUniformMatrix4fv(uni_proj, 1, GL_FALSE, &proj[0][0]);
    glUniform1f(uni_particle_scale, PARTICLE_SCALE * zoom);

    glDrawElementsInstanced(GL_TRIANGLE_FAN, 6, GL_UNSIGNED_BYTE, 0, static_cast<GLsizei>(amount));

    glBindVertexArray(0);
}


int main(int argc, char** argv)
{
    SDL_Window* window;
    SDL_GLContext gl_context;
    ImGuiIO io;
    if (!appInit(window, gl_context, io))
        return 1;

    constexpr char shader_vertex[] =
    "#version 330 core\n"
    ""
    "layout (location = 0) in vec2 aPos;"
    "layout (location = 1) in vec2 aInstancePos;"
    "layout (location = 2) in float aInstanceMass;"
    ""
    "out vec2 Pos;"
    "out float InstanceMass;"
    ""
    "uniform mat4 proj;"
    "uniform float particle_scale;"
    ""
    "void main()"
    "{"
    "   float radius = aInstanceMass * particle_scale;"
    "   vec2 final_pos = (aPos * radius) + aInstancePos;"
    "   gl_Position = proj * vec4(final_pos, 0.0, 1.0);"
    "   Pos = aPos;"
    "   InstanceMass = aInstanceMass;"
    "}";
    constexpr char shader_fragment[] =
    "#version 330 core\n"
    ""
    "in vec2 Pos;"
    "in float InstanceMass;"
    ""
    "out vec4 FragColor;"
    ""
    "void main()"
    "{"
    "    float distance = length(Pos);"
    "    float edgeThickness = fwidth(distance);"
    "    float alpha = 1.0 - smoothstep(1.0 - edgeThickness, 1.0, distance);"
    "    if (alpha == 0.0)"
    "    {"
    "        discard;"
    "    }"
    ""
    "    FragColor = vec4(1.0f, 1.0f, 1.0f, 1.0f);"
    "}";
    GLuint shader_id = createShader(shader_vertex, shader_fragment);

    size_t particles_amount = DEFAULT_PARTICLES_AMOUNT;
    Particles* particles = new Particles{particles_amount};
    ParticlesRenderer renderer;

    bool  paused = true;
    float time_scale = 1.0f;
    float zoom = 1.0f;
    glm::vec2 screen_position{0.0f};

    float accumulated_time = 0.0f;

    glm::vec2 prev_mouse_pos{WINDOW_SIZE / glm::vec2{2}};

    float delta_time = 0.0f;
    uint64_t previous_time = SDL_GetTicksNS();

    bool done  = false;
    while (!done)
    {
        // Calculate dt
        uint64_t current_time = SDL_GetTicksNS();
        delta_time = static_cast<float>(current_time - previous_time) / 1'000'000'000.0f;
        previous_time = current_time;

        // Get mouse pos
        glm::vec2 current_mouse_pos;
        SDL_MouseButtonFlags mouse_button = SDL_GetMouseState(&current_mouse_pos.x, &current_mouse_pos.y);
        if (mouse_button == SDL_BUTTON_LEFT)
        {
            screen_position -= (prev_mouse_pos - current_mouse_pos) / zoom;
        }
        prev_mouse_pos = current_mouse_pos;

        // Process events
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            ImGui_ImplSDL3_ProcessEvent(&event);

            if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
                done = true;

            if (event.key.key == SDLK_ESCAPE)
                done = true;

            if (event.key.type == SDL_EVENT_KEY_UP)
            {
                if (event.key.key == SDLK_SPACE)
                {
                    paused = !paused;
                }
                else if (event.key.key == SDLK_R)
                {
                    screen_position = {0.0f, 0.0f};
                    delete particles;
                    particles = new Particles{particles_amount};
                }
                else if (event.key.key == SDLK_L)
                {
                    particles->lockHoverdParticleInfo();
                }
                else if (event.key.key == SDLK_F)
                {
                    particles->lockFollowParticle();
                }
            }
        }
        
        glViewport(0, 0, static_cast<int>(WINDOW_SIZE.x), static_cast<int>(WINDOW_SIZE.y));
        glClearColor(BACKGROUND_COLOR.x, BACKGROUND_COLOR.y, BACKGROUND_COLOR.z, BACKGROUND_COLOR.a);
        glClear(GL_COLOR_BUFFER_BIT);

        // ImGui
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        // ImGui interface
        {
            ImGuiWindowFlags clear_hud =
                // ImGuiWindowFlags_NoBackground |
                ImGuiWindowFlags_NoCollapse |
                ImGuiWindowFlags_NoMove |
                ImGuiWindowFlags_NoTitleBar |
                ImGuiWindowFlags_AlwaysAutoResize;
            
            ImGui::SetNextWindowPos({0, 0});
            ImGui::Begin("Info", nullptr, clear_hud);
            ImGui::Text("Space Simulation%s", paused == true ? ": paused" : "");
            ImGui::Separator();
            ImGui::SetNextItemWidth(50);
            ImGui::Text("FPS: %.1f", 1.0f / delta_time);
            ImGui::SetNextItemWidth(50);
            ImGui::SliderFloat("Time scale", &time_scale, 0.0f, 15.0f, "%.2f");
            ImGui::SetNextItemWidth(50);
            ImGui::SliderFloat("Zoom", &zoom, 0.1f, 2.0f, "%.1f");
            ImGui::SetNextItemWidth(50);
            int current_amount = static_cast<int>(particles_amount);
            if (ImGui::DragInt("Particles amount", &current_amount, 1, 1, MAX_PARTICLES_AMOUNT))
                particles_amount = static_cast<size_t>(current_amount);
            ImGui::Text(" Living particles: %li", particles->amount);
            ImGui::End();

            particles->followParticle(current_mouse_pos, screen_position, zoom);
            particles->showHoveredParticleInfo(current_mouse_pos, screen_position, zoom) && mouse_button == SDL_BUTTON_LEFT;
        }

        // Calculate physics
        if (!paused)
        {
            accumulated_time += glm::min(delta_time, 0.05f) * time_scale;
            int completed_steps = 0;

            while (accumulated_time >= PHYSICS_DT && completed_steps <= MAX_PHYSICS_STEPS_PER_FRAME)
            {
                particles->update(PHYSICS_DT);

                accumulated_time -= PHYSICS_DT;
                ++completed_steps;
            }

            if (completed_steps == MAX_PHYSICS_STEPS_PER_FRAME)
                accumulated_time = 0.0f;
        }

        // Render
        renderer.render(particles, zoom, screen_position, shader_id);

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        SDL_GL_SwapWindow(window);
    }

    delete particles;
    glDeleteProgram(shader_id);

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();

    SDL_GL_DestroyContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return 0;
}
